"""Articulated Panda geometry for the native camera. All dimensions in metres."""

import numpy as np

from .arm import dynamics
from .camera import Pinhole
from .mesh import TriangleMesh

_WHITE = (227, 232, 234)
_RUBBER = (33, 38, 45)
_STEEL = (103, 117, 128)
_RED = (236, 55, 80)
_GREEN = (26, 212, 74)
_TABLE = (152, 156, 161)
_LIGHT = np.array([0.45, -0.4, 1.0])


class _Geometry:
    """Pack indexed parts by rigid frame for batched transforms."""

    def __init__(self):
        self.vertices = []
        self.faces = []
        self.colors = []
        self.frames = []
        self.labels = []
        self.count = 0

    def add(self, frame, vertices, faces, color):
        v = np.asarray(vertices, dtype=float)
        self.vertices.append(v)
        self.frames.append(np.full(len(v), frame, np.int32))
        self.faces.append(np.array(faces, dtype=np.int32) + self.count)
        self.count += len(v)
        self.colors.append(np.tile(np.array(color, np.uint8), (len(faces), 1)))
        self.labels.append(np.full(len(faces), frame, np.uint16))

    def box(self, frame, center, half, color):
        vertices = [(x, y, z) for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)]
        faces = []
        for a, b, c, d in [
            (0, 1, 3, 2),
            (4, 5, 7, 6),
            (0, 4, 6, 2),
            (1, 5, 7, 3),
            (0, 4, 5, 1),
            (2, 6, 7, 3),
        ]:
            faces.extend([(a, b, c), (a, c, d)])
        self.add(frame, np.array(center) + np.array(vertices) * half, faces, color)

    def spindle(self, frame, start, end, profile, color, segments=24):
        """Revolve a piecewise-linear profile around a link-local axis."""
        start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
        axis = end - start
        direction = axis / np.linalg.norm(axis)
        u = np.cross(direction, np.eye(3)[np.argmin(np.abs(direction))])
        u /= np.linalg.norm(u)
        t = np.arange(segments)[:, None] * (2 * np.pi / segments)
        ring = np.cos(t) * u + np.sin(t) * np.cross(direction, u)
        vertices = np.vstack([start + axis * z + ring * r for z, r in profile])
        faces = []
        for k in range(len(profile) - 1):
            for i in range(segments):
                a = k * segments + i
                b = k * segments + (i + 1) % segments
                faces.extend([(a, b, b + segments), (a, b + segments, a + segments)])
        last = (len(profile) - 1) * segments
        for i in range(1, segments - 1):
            faces.extend([(0, i, i + 1), (last, last + i, last + i + 1)])
        self.add(frame, vertices, faces, color)

    def drum(self, frame, z1, z2, radius, color):
        self.spindle(frame, (0, 0, z1), (0, 0, z2), [(0, radius), (1, radius)], color)

    def pack(self):
        return tuple(
            np.concatenate(data)
            for data in (self.vertices, self.frames, self.faces, self.colors, self.labels)
        )


def _arm_geometry(g, env):
    """Link housings follow the same joint frames as the dynamics."""
    body = env.articulation.body_names.index
    for i in range(1, 8):
        link = body(f"link{i}")
        offset = env.arm.offset[link]
        length = np.linalg.norm(offset)
        if length > 0.045:
            r = 0.059 - 0.002 * i
            g.spindle(
                env.arm.parent[link],
                (0, 0, 0),
                offset,
                [
                    (0, r * 0.76),
                    (0.11, r),
                    (0.30, 0.94 * r),
                    (0.66, r * 0.83),
                    (0.89, r),
                    (1.0, r * 0.86),
                ],
                _WHITE,
            )
        r = 0.063 - 0.002 * i
        g.spindle(
            link,
            (0, 0, -r),
            (0, 0, 0.69 * r),
            [(0, 0.61 * r), (0.2, 0.93 * r), (0.33, r), (0.82, r), (0.96, 0.94 * r), (1, 0.82 * r)],
            _WHITE,
        )
        g.drum(link, 0.69 * r, 0.73 * r, 0.77 * r, _RUBBER)
        g.drum(link, 0.73 * r, 0.75 * r, 0.62 * r, _STEEL)
    g.drum(body("link0"), 0, 0.042, 0.076, _RUBBER)
    flange = body("link7")
    g.spindle(
        flange,
        (0, 0, 0.025),
        (0, 0, 0.098),
        [(0, 0.051), (0.55, 0.049), (0.94, 0.044), (1, 0.039)],
        _WHITE,
    )
    g.drum(flange, 0.077, 0.082, 0.049, _RUBBER)
    g.drum(flange, 0.097, 0.1065, 0.042, _STEEL)
    hand = body("right_gripper")
    g.drum(hand, 0, 0.008, 0.043, _RUBBER)
    g.box(hand, (0, 0, 0.025), (0.054, 0.027, 0.017), _WHITE)
    g.box(hand, (0, 0, 0.045), (0.057, 0.025, 0.005), _RUBBER)
    g.box(hand, (0, 0, 0.051), (0.046, 0.013, 0.001), _STEEL)
    for sign in (-1, 1):
        g.spindle(
            hand,
            (sign * 0.052, 0, 0.026),
            (sign * 0.069, 0, 0.026),
            [(0, 0.019), (0.54, 0.018), (0.91, 0.014), (1, 0.011)],
            _WHITE,
        )
        g.box(hand, (0, sign * 0.0275, 0.026), (0.027, 0.001, 0.009), _RUBBER)
        g.box(hand, (0, sign * 0.029, 0.026), (0.018, 0.0006, 0.0015), (53, 207, 218))
        g.box(hand, (sign * 0.037, 0, 0.004), (0.003, 0.019, 0.003), _STEEL)
    for link, sign in zip(env.fingers, (1, -1), strict=True):
        if env.link_pairs is not None:
            g.box(link, (0, sign * 0.01, 0.004), (0.011, 0.009, 0.004), _STEEL)
            g.box(link, (0, sign * 0.009, 0.019), (0.009, 0.007, 0.014), _RUBBER)
            g.box(link, (0, sign * 0.01, 0.041), (0.008, 0.004, 0.008), _RUBBER)
            g.box(link, (0, sign * 0.003, 0.041), (0.008, 0.003, 0.008), (75, 81, 86))
            continue
        g.box(link, (0, 0, 0.004), (0.011, 0.009, 0.004), _STEEL)
        g.box(link, (0, -sign * 0.004, 0.019), (0.009, 0.005, 0.014), _RUBBER)
        g.box(link, (0, 0, 0.039), (0.008, 0.006, 0.012), _RUBBER)
        g.box(link, (0, sign * 0.007, 0.041), (0.008, 0.001, 0.008), (75, 81, 86))
        for z in (0.036, 0.04, 0.044):
            g.box(link, (0, sign * 0.008, z), (0.007, 0.0002, 0.00045), _STEEL)


class PandaCamera:
    """RGB, optical depth and instance IDs for robot, table, markers and packages.

    ID 1 is the table, 2 and 3 are targets, 10+i identifies payload i.
    Robot IDs equal 100 plus the link index. ID zero is background.
    Moving fixtures use 200 plus their index. Fixed scene geometry uses
    1000 plus its index. Virtual targets
    are RGB annotations without any depth or ID.
    """

    def __init__(self, env, size=128, *, camera=None, samples=1):
        self.env = env
        self.samples = samples
        self.camera = camera or Pinhole(
            size, size, (0.70, 0, 0.91), (0.315, 0, env.floor), light=_LIGHT
        )
        self.geometry = None

    def configure(self, targets, *, virtual_targets=False):
        g = _Geometry()
        floor = self.env.floor
        if self.env.ground_plane:
            g.box(1, (0.35, 0, floor - 0.025), (0.25, 0.32, 0.025), _TABLE)
        self.background = None
        if self.env.scene is not None:
            if len(self.env.scene.shapes) > 64536:
                raise ValueError("Too many scene labels for uint16")
            fixed = _Geometry()
            for label, shape in enumerate(self.env.scene.shapes, 1000):
                if isinstance(shape, TriangleMesh):
                    fixed.add(label, shape.vertices, shape.faces, _TABLE)
                elif shape.radius is None:
                    fixed.box(label, (0.0, 0.0, 0.0), shape.half, _TABLE)
                    fixed.vertices[-1] = fixed.vertices[-1] @ shape.rotation.T + shape.position
                else:
                    dz = np.array([0.0, 0.0, shape.radius])
                    profile = [
                        ((1 - np.cos(t)) / 2, shape.radius * np.sin(t))
                        for t in np.linspace(0, np.pi, 16)
                    ]
                    fixed.spindle(label, shape.position - dz, shape.position + dz, profile, _STEEL)
            fv, _, ff, fc, fl = fixed.pack()
            self.background = self.camera.render(fv, ff, fc, fl, samples=self.samples)
        markers = _Geometry() if virtual_targets and targets is not None else g
        for idx, (key, color) in enumerate(
            (("blue", (19, 94, 243)), ("orange", (255, 116, 18))), 2
        ):
            if targets is not None:
                markers.box(idx, (*targets[key], floor + 0.0001), (0.035, 0.035, 0.0001), color)
        self.overlay = None
        if markers is not g:
            mv, _, mf, mc, ml = markers.pack()
            self.overlay = self.camera.render(mv, mf, mc, ml, samples=self.samples)
        if len(self.env.bodies) > 90:
            raise ValueError("Panda camera supports at most 90 payloads")
        for i, b in enumerate(self.env.bodies):
            color = (_RED, _GREEN)[i % 2]
            if b.solid is not None:
                g.add(10 + i, b.solid.vertices, b.solid.faces, color)
            elif b.radius is None:
                g.box(10 + i, (0, 0, 0), b.half, color)
            else:
                r = b.radius
                theta = np.linspace(0, np.pi, 16)
                g.spindle(
                    10 + i,
                    (0, 0, -r),
                    (0, 0, r),
                    [((1 - np.cos(t)) / 2, r * np.sin(t)) for t in theta],
                    color,
                )
        if len(self.env.fixtures) > 800:
            raise ValueError("Too many moving fixture IDs")
        for index, fixture in enumerate(self.env.fixtures, 200):
            for part in fixture.parts:
                if part.radius is None:
                    g.box(index, (0, 0, 0), part.half, _STEEL)
                    g.vertices[-1] = g.vertices[-1] @ part.rotation.T + part.position
                else:
                    dz = np.array([0.0, 0.0, part.radius])
                    profile = [
                        ((1 - np.cos(t)) / 2, part.radius * np.sin(t))
                        for t in np.linspace(0, np.pi, 16)
                    ]
                    g.spindle(index, part.position - dz, part.position + dz, profile, _STEEL)
        v, frames, f, colors, labels = g.pack()
        self.object_count = len(self.env.bodies)
        arm = _Geometry()
        _arm_geometry(arm, self.env)
        av, af, tri, ac, al = arm.pack()
        self.geometry = (
            np.concatenate((v, av)),
            np.concatenate((frames, af + 100)),
            np.concatenate((f, tri + len(v))),
            np.concatenate((colors, ac)),
            np.concatenate((labels, al + 100)),
        )
        self.rotations = np.repeat(np.eye(3)[None], 200 + len(self.env.fixtures), axis=0)
        self.origins = np.zeros((len(self.rotations), 3))
        self.casters = self.geometry[2][self.geometry[4] >= 10]

    def capture(self, obs):
        if self.geometry is None or len(self.env.bodies) != self.object_count:
            raise ValueError("Configure camera geometry after reset")
        _, _, pos, rot = dynamics(self.env.arm, obs["q"], obs["v"])
        self.origins[100 : 100 + len(pos)] = pos
        self.rotations[100 : 100 + len(pos)] = rot
        for i, fixture in enumerate(self.env.fixtures):
            self.origins[200 + i], self.rotations[200 + i] = fixture.transform(obs["fixture_q"][i])
        objects = slice(10, 10 + self.object_count)
        self.origins[objects] = obs.get("body_position", obs["object"])
        self.rotations[objects] = obs.get("body_rotation", obs["rotation"])
        v, frames, faces, colors, labels = self.geometry
        world = np.einsum("nij,nj->ni", self.rotations[frames], v) + self.origins[frames]
        result = self.camera.render(world, faces, colors, labels, samples=self.samples)
        if self.background is not None:
            z = self.background.depth
            front = (z > 0) & ((result.depth == 0) | (z < result.depth))
            for field, background in zip(result, self.background, strict=True):
                field[front] = background[front]
        marked = (result.instance >= 1) & (result.instance <= 3)
        if self.overlay is not None:
            z = self.overlay.depth
            marked = (z > 0) & ((result.depth == 0) | (z < result.depth))
            result.rgb[marked] = self.overlay.rgb[marked]
        # Project only the moving geometry onto the tabletop. The shadow
        # affects radiance alone, leaving depth and object identity intact.
        light = self.camera.basis.T @ self.camera.light
        if light[2] > 0:
            heights = world[:, 2] - self.env.floor
            cast = self.casters[np.max(heights[self.casters], axis=1) > 0]
            shadow = world - np.maximum(0.0, heights[:, None]) * light / light[2]
            mask = np.pad(self.camera._coverage(shadow, cast), 1)
            overlap = sum(
                mask[i : i + self.camera.height, j : j + self.camera.width]
                for i in range(3)
                for j in range(3)
            )
            weight = np.where(marked, overlap, 0)
            result.rgb[:] = result.rgb * (1.0 - 0.025 * weight[..., None])
        return result
