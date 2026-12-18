"""Small free-surface, sheet and elastic experiments for interactive replay."""

import numpy as np

from .elastic import Elastic, SoftBody
from .elastic_trials import ElasticExperiment
from .experiments import BLUE, GOLD, NAVY, RED, STEEL, TEAL, Experiment, Part
from .flow import Current
from .liquid import Boundary, Liquid
from .sheet import Material, Sheet


def _grid(shape, offset=(0, 0, 0), spacing=0.008):
    return (np.indices(shape).reshape(3, -1).T + 0.5) * spacing + offset


class Tank(Experiment):
    def tank(self):
        self.cloud = Part(
            "Water",
            "#208dec",
            self.water.x,
            np.empty((0, 3), int),
            dynamic=True,
            radius=0.4 * self.water.dx,
        )
        self.parts.append(self.cloud)
        x, y, z = self.water.extent
        self.primitive(
            "Bed", NAVY, (x / 2, y / 2, -0.006), half=(x / 2 + 0.008, y / 2 + 0.008, 0.006)
        )
        for i, (cx, cy) in enumerate(((0, 0), (x, 0), (0, y), (x, y))):
            self.primitive(f"Corner {i + 1}", STEEL, (cx, cy, z / 2), half=(0.002, 0.002, z / 2))
        for i, cy in enumerate((0, y)):
            self.primitive(f"Rim {i + 1}", STEEL, (x / 2, cy, z), half=(x / 2, 0.002, 0.002))


class Water(Tank):
    controls = {
        "dam": ("gravity", 0, 12, "m/s²"),
        "slosh": ("lateral acceleration", -6, 6, "m/s²"),
        "jets": ("jet speed", 0, 1.8, "m/s"),
        "fountain": ("inlet speed", 0, 1.9, "m/s"),
        "paddle": ("wave frequency", 0, 4, "Hz"),
        "plunge": ("probe speed", 0, 0.9, "m/s"),
        "stir": ("arm speed", -15, 15, "rad/s"),
        "cascade": ("stream speed", 0, 1.3, "m/s"),
    }

    hz = 50

    def __init__(self, name, hz):
        super().__init__(name, hz)
        self.phase = self.reaction = 0.0
        self.tools = []
        self.inlet = name in ("jets", "fountain", "cascade")
        self.packets = 0.0
        self.flow = 0.0
        cells = (20, 6, 14)
        points = _grid((40, 12, 3))
        if name == "dam":
            points = _grid((9, 12, 21))
        elif name == "stir":
            cells = (14, 14, 12)
            points = _grid((28, 28, 3))
        elif name == "plunge":
            cells = (14, 10, 15)
            points = _grid((28, 20, 5))
        elif self.inlet:
            points = _grid((40, 12, 1))
        if name in ("paddle", "stir"):
            # Exclude the submerged part of the initial moving boundary.
            center = (0.047, 0.048, 0.038) if name == "paddle" else (0.17, 0.112, 0.031)
            points = points[np.linalg.norm(points - center, axis=1) >= 0.031]
        self.water = Liquid(points, 0.008**3, cells, 0.016, bed_drag=0.08)
        self.tank()
        x = self.water.extent[0]
        if name == "jets":
            for i, cx in enumerate((0, x)):
                self.primitive(
                    f"Nozzle {i + 1}", GOLD, (cx, 0.048, 0.164), half=(0.014, 0.019, 0.019)
                )
        if name in ("cascade", "fountain"):
            self.primitive(
                "Inlet",
                GOLD,
                (0.026, 0.048, 0.19) if name == "cascade" else (0.16, 0.048, 0.016),
                half=(0.016, 0.016, 0.016),
            )
        if name == "cascade":
            for i, (cx, cz) in enumerate(((0.122, 0.115), (0.21, 0.065))):
                self.tools.append(
                    (
                        self.primitive(f"Deflector {i + 1}", TEAL, (cx, 0.048, cz), radius=0.034),
                        0.034,
                    )
                )
        elif name in ("plunge", "paddle", "stir"):
            if name == "plunge":
                center = (0.112, 0.08, 0.19)
            radius = 0.043 if name == "plunge" else 0.031
            self.tools.append((self.primitive("Probe", GOLD, center, radius=radius), radius))
        self.initial = len(points)

    def advance(self, u):
        water = self.water
        dt = 0.0004
        gravity = (u if self.name == "slosh" else 0, 0, -u if self.name == "dam" else -9.81)
        self.reaction = 0
        before = water.mass
        for step in range(50):
            if self.inlet and step % 25 == 0:
                # Inject at most one 8 mm layer per 10 ms. Slow streams
                # accumulate fractional layers instead of overlapping points.
                self.packets += min(1.0, u * 0.01 / 0.008)
                if self.packets >= 1:
                    self.packets -= 1
                    self.emit(u)

            boundaries = []
            for tool, radius in self.tools:
                old = tool.position.copy()
                if self.name == "plunge":
                    tool.position[2] = max(0.045, old[2] - dt * u)
                elif self.name == "paddle":
                    self.phase += dt * u * 2 * np.pi
                    tool.position[0] = 0.047 + 0.036 * (1 - np.cos(self.phase))
                elif self.name == "stir":
                    self.phase += dt * u
                    tool.position[:2] = 0.112 + 0.058 * np.array(
                        [np.cos(self.phase), np.sin(self.phase)]
                    )
                boundaries.append(Boundary(tuple(old), radius, tuple((tool.position - old) / dt)))
            impulse = water.step(dt, gravity=gravity, boundaries=boundaries)
            self.reaction += np.linalg.norm(impulse, axis=1).sum() * self.hz
        self.cloud.xyz = water.x
        self.flow = (water.mass - before) * 1000 * self.hz

    def emit(self, u):
        if self.name == "jets":
            for x, s in ((0.018, 1), (0.294, -1)):
                self.water.emit(_grid((1, 3, 3), (x, 0.036, 0.152)), (s * u, 0, 0))
        elif self.name == "fountain":
            self.water.emit(_grid((3, 3, 1), (0.148, 0.036, 0.034)), (0, 0, u))
        elif self.name == "cascade":
            self.water.emit(_grid((1, 3, 3), (0.042, 0.036, 0.178)), (u, 0, 0))

    def measure(self):
        w = self.water
        signals = {
            "center_mm": w.x[:, 0].mean() * 1000,
            "crest_mm": w.x[:, 2].max() * 1000,
            "right_ml": np.sum(w.x[:, 0] > w.extent[0] / 2) * w.volume * 1e6,
            "speed_m_s": np.linalg.norm(w.v, axis=1).max(),
            "water_ml": w.mass * 1000,
        }
        if self.name == "jets":
            # Sample a single grid cell at the collision plane, excluding the nozzles.
            middle = np.abs(w.x[:, 0] - w.extent[0] / 2) < 0.008
            signals["center_crest_mm"] = w.x[middle, 2].max(initial=0) * 1000
        if self.inlet:
            signals["flow_ml_s"] = self.flow
        if self.name == "cascade":
            tracer = w.x[self.initial :]
            signals["stream_mm"] = tracer[:, 0].mean() * 1000 if len(tracer) else 0.0
        if self.tools:
            signals["reaction_N"] = self.reaction
        if self.name == "stir":
            signals["circulation"] = np.mean(
                (w.x[:, 0] - 0.112) * w.v[:, 1] - (w.x[:, 1] - 0.112) * w.v[:, 0]
            )
        return signals


class Cloth(Experiment):
    controls = {
        "curtain": ("crosswind", -5, 5, "m/s"),
        "hammock": ("center load", 0, 1.2, "N"),
        "fold": ("edge speed", 0, 1, "m/s"),
        "sail": ("wind", 0, 9, "m/s"),
        "napkin": ("lift speed", 0, 0.8, "m/s"),
    }

    hz = 50

    def __init__(self, name, hz):
        super().__init__(name, hz)
        self.center = 8 * 13 + 6  # Middle vertex of the 17 by 13 sheet
        i, j = np.indices((17, 13)).reshape(2, -1)
        x = np.column_stack((i * 0.02, j * 0.02, np.full(i.shape, 0.22)))
        edge = i == 0
        self.travel = 0
        if name in ("sail", "curtain"):
            x[:, 1] = 0
            x[:, 2] = 0.34 - j * 0.02
            pinned = (j == 0) if name == "curtain" else ((i % 16 == 0) & (j % 12 == 0))
            self.primitive("Top bar", NAVY, (0.16, 0, 0.35), half=(0.184, 0.009, 0.009))
            if name == "sail":
                for k in (0, 16):
                    self.primitive(
                        f"Post {k // 16 + 1}", STEEL, (k * 0.02, 0, 0.17), half=(0.006, 0.006, 0.17)
                    )
        elif name == "hammock":
            pinned = edge | (i == 16)
            for k in (0, 16):
                self.primitive(
                    f"Rail {k // 16 + 1}", NAVY, (k * 0.02, 0.12, 0.22), half=(0.006, 0.145, 0.008)
                )
        else:
            x[:, 2] = 0.004
            self.primitive("Table", NAVY, (0.16, 0.12, -0.01), half=(0.19, 0.15, 0.01))
            pinned = edge | (i == 16) if name == "fold" else ((i == 0) & (j == 0))
        k = (i * 13 + j)[(i < 16) & (j < 12)]
        faces = (k[:, None, None] + np.array([[0, 13, 1], [1, 13, 14]])).reshape(-1, 3)
        self.cloth = Sheet(x, faces, Material(0.16, 0.0006, 700, 0.00008))
        self.cloth.pinned[:] = pinned
        self.rest = x.copy()
        self.pull = pinned & edge
        self.load = (abs(i - 8) <= 1) & (abs(j - 6) <= 1)
        colors = {"curtain": BLUE, "hammock": TEAL, "fold": RED, "sail": GOLD, "napkin": "#855dd1"}
        self.parts.append(Part("Fabric", colors[name], self.cloth.x, faces, dynamic=True))
        self.clips = []
        for idx in np.flatnonzero(pinned & (i % 4 == 0) & (j % 4 == 0)):
            self.clips.append(
                (idx, self.primitive(f"Clip {idx + 1}", GOLD, x[idx], half=(0.009, 0.009, 0.009)))
            )
        if name == "hammock":
            self.marker = self.primitive(
                "Load marker", GOLD, x[self.center] + [0, 0, 0.012], radius=0.012
            )

    def advance(self, u):
        sheet = self.cloth
        wind = Current(1.2, velocity=(0, u, 0)) if self.name in ("curtain", "sail") else None
        for _ in range(10):
            dt = 0.002
            self.travel += dt * u
            if self.name == "napkin":
                sheet.targets[self.pull, 2] = 0.004 + min(0.25, self.travel)
            elif self.name == "fold":
                angle = min(np.pi * 0.95, self.travel / 0.14)
                sheet.targets[self.pull, 0] = 0.14 * (1 - np.cos(angle))
                sheet.targets[self.pull, 2] = 0.004 + 0.14 * np.sin(angle)
            forces = -sheet.mass[:, None] * sheet.v * 3
            if self.name == "hammock":
                forces[self.load, 2] -= u / self.load.sum()
            sheet.step(dt, iterations=6, floor=0, fluid=wind, forces=forces)
        for idx, clip in self.clips:
            clip.position[:] = sheet.x[idx]
        if self.name == "hammock":
            self.marker.position[:] = sheet.x[self.center] + [0, 0, 0.012]

    def measure(self):
        x = self.cloth.x
        return {
            "center_height_mm": x[self.center, 2] * 1000,
            "deflection_mm": np.abs(x[:, 1] - self.rest[:, 1]).max() * 1000,
            "mean_height_mm": x[:, 2].mean() * 1000,
            "edge_mm": x[6, 0] * 1000,
            "speed_m_s": np.linalg.norm(self.cloth.v, axis=1).max(),
        }


class Rubber(ElasticExperiment):
    controls = {
        "beam": ("tip load", -1, 1, "N"),
        "twist": ("twisting speed", -6, 6, "rad/s"),
        "foam": ("compression speed", 0, 0.22, "m/s"),
        "stretch": ("pull speed", 0, 0.23, "m/s"),
        "bounce": ("downward force", 0, 3, "N"),
    }

    hz = 100

    def __init__(self, name, hz):
        super().__init__(name, hz)
        horizontal = name in ("beam", "stretch")
        size = (0.24, 0.06, 0.06) if horizontal else (0.09, 0.09, 0.15)
        origin = np.array((0, 0, 0.12 if horizontal else 0.09 if name == "bounce" else 0.02))
        mat = Elastic.blatz_ko(450, 6000) if name == "foam" else Elastic(750, 16000, 45000)
        b = self.body = SoftBody.block(
            size,
            (8, 2, 2) if horizontal else (3, 3, 5),
            mat,
            origin=origin,
            split="alternating" if name == "beam" else "diagonal",
        )
        self.axis = 0 if horizontal else 2
        edge = b.rest[:, self.axis]
        self.tip = edge == edge.max()
        self.base = edge == edge.min()
        self.travel = 0
        self.force = 0
        if name != "bounce":
            b.pinned[self.base] = True
            if name != "beam":
                b.pinned[self.tip] = True
        self.solid(
            "Material",
            {"beam": TEAL, "foam": GOLD, "stretch": RED, "twist": BLUE, "bounce": "#9c68d4"}[name],
            b,
        )
        center = origin + np.array(size) / 2
        half = np.array(size) * 0.5 + 0.018
        half[self.axis] = 0.01
        for upper in (False, True):
            if name == "bounce" or (upper and name == "beam"):
                continue
            pos = center.copy()
            pos[self.axis] = edge.max() + 0.01 if upper else edge.min() - 0.01
            plate = self.primitive(
                "Moving jaw" if upper else "Clamp", STEEL if upper else NAVY, pos, half=half
            )
            if upper:
                self.jaw = plate
                self.home = pos
        if name == "bounce":
            self.primitive("Floor", NAVY, (0.045, 0.045, -0.009), half=(0.14, 0.14, 0.009))
        if horizontal:
            self.primitive("Support", STEEL, (-0.01, 0.03, 0.06), half=(0.01, 0.048, 0.06))

    def advance(self, u):
        b = self.body
        n = int(np.ceil(1 / self.hz / b.max_dt))
        dt = 1 / self.hz / n
        for _ in range(n):
            self.travel += dt * u
            forces = -b.v * b.mass[:, None] * (3 if self.name == "bounce" else 15)
            if self.name == "beam":
                forces[self.tip, 2] -= u / self.tip.sum()
            elif self.name == "bounce":
                forces[:, 2] -= u * b.mass / b.mass.sum()
            elif self.name == "twist":
                c, s = np.cos(self.travel), np.sin(self.travel)
                R = self.jaw.rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
                b.targets[self.tip] = (b.rest[self.tip] - self.home) @ R.T + self.home
            else:
                dx = min(self.travel, 0.05) * (-1 if self.name == "foam" else 1)
                self.jaw.position[self.axis] = self.home[self.axis] + dx
                b.targets[self.tip, self.axis] = b.rest[self.tip, self.axis] + dx
            reaction = b.step(
                dt, forces=forces, gravity=(0, 0, -9.81 if self.name == "bounce" else 0), floor=0
            )
            self.force = (
                np.linalg.norm(
                    reaction.sum(axis=0)
                    if self.name == "bounce"
                    else reaction[self.base].sum(axis=0)
                )
                / dt
            )

    def measure(self):
        b = self.body
        return dict(
            tip_mm=b.x[self.tip, 2].mean() * 1000,
            span_mm=np.ptp(b.x[:, self.axis]) * 1000,
            energy_mJ=b.energy() * 1000,
            stress_kPa=self.stress(),
            reaction_N=self.force,
            **({"twist_rad": self.travel} if self.name == "twist" else {}),
        )
