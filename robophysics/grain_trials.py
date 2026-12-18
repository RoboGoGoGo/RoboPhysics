"""Bulk transport through gates, screens and tools with actual sphere contacts."""

import numpy as np

from .experiments import BLUE, GOLD, NAVY, RED, STEEL, TEAL, Experiment, Part
from .grains import Grains
from .scene import Fixed


def _pack(shape, center, spacing=0.018):
    points = np.indices(shape).reshape(3, -1).T
    return (points - (np.array(shape) - 1) / 2) * spacing + center


class GrainTrial(Experiment):
    hz = 50
    controls = {
        "hopper": ("gate speed", 0, 0.28, "m/s"),
        "sieve": ("screen amplitude", 0, 16, "mm"),
        "plow": ("blade speed", 0, 0.52, "m/s"),
        "penetration": ("probe speed", 0, 0.20, "m/s"),
        "avalanche": ("gate lift", 0, 0.65, "m/s"),
        "mixer": ("rake speed", 0, 0.35, "m/s"),
        "pins": ("lateral acceleration", -2, 2, "m/s²"),
        "shaker": ("stroke amplitude", 0, 12, "mm"),
    }

    def __init__(self, name, hz):
        super().__init__(name, hz)
        self.tools = []
        self.walls = []
        self.clouds = []
        self.time = self.travel = self.load = self.peak = self.stroke = 0.0
        width = 0.09
        height = 0.28 if name in ("hopper", "sieve", "avalanche") else 0.15
        if name == "pins":
            width, height = 0.019, 0.365
        if name == "shaker":
            height = 0.21
        # The transparent front and back are represented by their bottom rails.
        for sign in (-1, 1):
            self.walls.append(
                Fixed(
                    [0, sign * (width / 2 + 0.004), height / 2],
                    half_extents=(0.20, 0.004, height / 2),
                )
            )
            self.primitive(
                "Front rail" if sign < 0 else "Rear rail",
                STEEL,
                (0, sign * (width / 2 + 0.004), 0.003),
                half=(0.17, 0.004, 0.003),
            )
            self.box(
                "Left wall" if sign < 0 else "Right wall",
                STEEL,
                sign * 0.165,
                height / 2,
                0.005,
                height / 2,
                tool=name == "sieve",
            )
        if name != "shaker":
            self.box("Bed", NAVY, 0, -0.006, 0.195 if name == "sieve" else 0.17, 0.006)
        if name == "hopper":
            for sign in (-1, 1):
                self.box(
                    "Left chute" if sign < 0 else "Right chute",
                    TEAL,
                    sign * 0.043,
                    0.193,
                    0.004,
                    0.077,
                )
            self.box("Slide", RED, 0, 0.111, 0.041, 0.005, tool=True)
            self.add("Feed", GOLD, _pack((4, 4, 8), (0, 0, 0.189)))
        elif name == "sieve":
            for i in range(-6, 7):
                self.box(f"Bar {i + 7}", TEAL, 0.026 * i, 0.116, 0.004, 0.004, tool=True)
            points = _pack((11, 3, 3), (0, 0, 0.168), 0.026)
            coarse = np.arange(len(points)) % 4 == 0
            self.add("Fine", GOLD, points[~coarse], 0.0072)
            self.add("Coarse", BLUE, points[coarse], 0.012)
        elif name == "plow":
            self.box("Blade", TEAL, -0.141, 0.038, 0.006, 0.036, tool=True)
            self.add("Pile", GOLD, _pack((5, 4, 4), (-0.073, 0, 0.04)))
            self.primitive(
                "Finish", RED, (0.05, -width / 2 - 0.004, 0.007), half=(0.002, 0.005, 0.007)
            )
        elif name == "penetration":
            self.tools.append(self.primitive("Probe", RED, (0, 0, 0.135), radius=0.03))
            self.add("Bed grains", GOLD, _pack((10, 4, 5), (0, 0, 0.046)))
        elif name == "avalanche":
            self.box("Retaining gate", BLUE, -0.06, 0.092, 0.004, 0.092, tool=True)
            points = _pack((5, 4, 9), (-0.112, 0, 0.082))
            # Offset alternating layers to make the loose column collapse.
            points[1::2, 0] += 0.003
            points[::2, 0] -= 0.003
            self.add("Bank", GOLD, points)
        elif name == "mixer":
            for sign in (-1, 1):
                self.box(
                    "Front rake" if sign < 0 else "Rear rake",
                    NAVY,
                    sign * 0.14,
                    0.032,
                    0.005,
                    0.031,
                    tool=True,
                    y=sign * 0.028,
                    dy=0.017,
                )
                self.add(
                    "Amber" if sign < 0 else "Blue",
                    GOLD if sign < 0 else BLUE,
                    _pack((6, 4, 3), (sign * 0.069, 0, 0.028)),
                )
        elif name == "pins":
            for row in range(4):
                for i in range(row + 2):
                    self.box(
                        f"Peg {row + 1}.{i + 1}",
                        TEAL,
                        (i - (row + 1) / 2) * 0.058,
                        0.217 - row * 0.046,
                        0.009,
                        0.009,
                        angle=np.pi / 4,
                    )
            self.box("Divider", NAVY, 0, 0.018, 0.004, 0.018)
            self.add("Shot", GOLD, _pack((5, 1, 5), (0, 0, 0.304)), 0.008)
        else:
            self.box("Platform", TEAL, 0, 0.012, 0.16, 0.006, tool=True)
            self.add("Beads", GOLD, _pack((12, 4, 2), (0, 0, 0.038)))

        self.grains = Grains(
            np.vstack([p.xyz for p in self.clouds]),
            np.repeat([p.radius for p in self.clouds], [len(p.xyz) for p in self.clouds]),
            density=1400,
            stiffness=10000,
            damping=0.22 if name in ("pins", "shaker") else 0.38,
        )
        start = 0
        for p in self.clouds:
            p.xyz = self.grains.x[start : start + len(p.xyz)]
            start += len(p.xyz)
        self.home = np.array([tool.position for tool in self.tools]).reshape(-1, 3)

    def box(self, label, color, x, z, dx, dz, *, tool=False, y=0.0, dy=0.047, angle=0.0):
        center = (x, y, z)
        half = (dx, dy, dz)
        p = self.primitive(label, color, center, half=half)
        if angle:
            c, s = np.cos(angle), np.sin(angle)
            p.rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        if tool:
            self.tools.append(p)
        else:
            self.walls.append(Fixed(center, half_extents=half, rotation=p.rotation))

    def add(self, label, color, points, radius=0.0085):
        cloud = Part(label, color, points, np.empty((0, 3), int), dynamic=True, radius=radius)
        self.clouds.append(cloud)
        self.parts.append(cloud)

    def advance(self, u):
        self.time += 1 / self.hz
        self.travel += u / self.hz
        targets = self.home.copy()
        if self.name == "hopper":
            targets[:, 0] += min(0.082, self.travel)
        elif self.name == "sieve":
            requested = u * 0.001 * np.sin(2 * np.pi * 5 * self.time)
            # Limit the change of amplitude when the controller switches mid-stroke.
            self.stroke += np.clip(requested - self.stroke, -0.010, 0.010)
            targets[:, 0] += self.stroke
        elif self.name == "plow":
            targets[:, 0] += min(0.235, self.travel)
        elif self.name == "penetration":
            targets[:, 2] -= min(0.077, self.travel)
        elif self.name == "avalanche":
            targets[:, 2] += min(0.125, self.travel)
        elif self.name == "mixer":
            targets[:, 0] -= np.sign(self.home[:, 0]) * min(0.24, self.travel)
        elif self.name == "shaker":
            targets[:, 2] += u * 0.001 * np.sin(2 * np.pi * 13 * self.time)
        walls = self.walls.copy()
        velocity = np.zeros((len(walls) + len(self.tools), 3))
        for i, tool in enumerate(self.tools):
            velocity[len(walls)] = (targets[i] - tool.position) * self.hz
            if self.name == "penetration":
                walls.append(Fixed(tool.position, radius=0.03))
            else:
                walls.append(Fixed(tool.position, half_extents=tool.xyz.max(0)))
        impulse = self.grains.step(
            0.00004,
            steps=500,
            walls=walls,
            velocity=velocity,
            gravity=(u if self.name == "pins" else 0.0, 0.0, -9.81),
        )
        for p, target in zip(self.tools, targets, strict=True):
            p.position[:] = target
        self.load = np.linalg.norm(impulse[len(self.walls) :, :3], axis=1).sum() * self.hz
        self.peak = max(self.peak, self.load)

    def measure(self):
        g = self.grains
        x, _, z = g.x.T
        result = {
            "centroid_mm": np.average(x, weights=g.mass) * 1000,
            "bed_height_mm": (z + g.radius).max() * 1000,
            "kinetic_mJ": g.kinetic() * 1000,
            "total_g": g.mass.sum() * 1000,
        }
        if self.tools:
            result.update(reaction_N=self.load, peak_N=self.peak)
        if self.name == "hopper":
            result["dispensed_g"] = g.mass[z < 0.095].sum() * 1000
        elif self.name == "sieve":
            result["fines"] = int(np.sum(self.clouds[0].xyz[:, 2] < 0.1))
            result["oversize"] = int(np.sum(self.clouds[1].xyz[:, 2] < 0.1))
        elif self.name == "plow":
            result["delivered_g"] = g.mass[x > 0.05].sum() * 1000
        elif self.name == "penetration":
            result["depth_mm"] = 1000 * min(0.077, self.travel)
        elif self.name == "avalanche":
            result["runout_mm"] = x.max() * 1000
        elif self.name == "mixer":
            result["exchanged"] = int(
                np.sum(self.clouds[0].xyz[:, 0] > 0) + np.sum(self.clouds[1].xyz[:, 0] < 0)
            )
        elif self.name == "pins":
            result["right_count"] = int(np.sum((x > 0) & (z < 0.05)))
        else:
            result["mean_lift_mm"] = 1000 * np.mean(z)
        return result
