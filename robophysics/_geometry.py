"""Indexed primitives shared by the native cameras."""

import numpy as np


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

    def box(self, frame, center, half, color, rotation=None):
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
        offsets = np.array(vertices) * half
        if rotation is not None:
            offsets = offsets @ rotation.T
        self.add(frame, np.array(center) + offsets, faces, color)

    def sphere(self, frame, center, radius, color):
        center = np.asarray(center)
        height = np.array([0.0, 0.0, radius])
        angles = np.linspace(0.0, np.pi, 13)
        profile = zip((1 - np.cos(angles)) / 2, radius * np.sin(angles), strict=True)
        self.spindle(frame, center - height, center + height, list(profile), color)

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
