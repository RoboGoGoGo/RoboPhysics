"""Headless calibrated pinhole camera and CPU triangle rasterization."""

from typing import NamedTuple

import numpy as np

from ._backend import njit
from ._math import _cross, _dot
from .arm import _array


class Frame(NamedTuple):
    rgb: np.ndarray
    depth: np.ndarray
    instance: np.ndarray


@njit(cache=True)
def _triangle(a, b, c, focal, colors, label, rgb, depth, labels):
    height, width = labels.shape
    # Pixel centers have integer coordinates.
    cx, cy = (width - 1) * 0.5, (height - 1) * 0.5
    x0, y0 = cx + focal * a[0] / a[2], cy + focal * a[1] / a[2]
    x1, y1 = cx + focal * b[0] / b[2], cy + focal * b[1] / b[2]
    x2, y2 = cx + focal * c[0] / c[2], cy + focal * c[1] / c[2]
    left = int(np.ceil(max(0.0, min(x0, x1, x2))))
    right = int(np.floor(min(width - 1.0, max(x0, x1, x2))))
    top = int(np.ceil(max(0.0, min(y0, y1, y2))))
    bottom = int(np.floor(min(height - 1.0, max(y0, y1, y2))))
    if left > right or top > bottom:
        return
    area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
    if abs(area) < 1e-12:
        return
    du, dv = (y2 - y0) / area, (y0 - y1) / area
    for py in range(top, bottom + 1):
        u = (left - x0) * du - (py - y0) * (x2 - x0) / area
        v = (left - x0) * dv + (py - y0) * (x1 - x0) / area
        for px in range(left, right + 1):
            w = 1.0 - u - v
            if depth is None:
                if min(u, v, w) >= -1.0e-10:
                    labels[py, px] = 1
            elif min(u, v, w) >= -1.0e-10:
                z = 1.0 / (w / a[2] + u / b[2] + v / c[2])
                if z < depth[py, px]:
                    depth[py, px] = z
                    labels[py, px] = label
                    for ch in range(3):
                        rgb[py, px, ch] = colors[ch]
            u += du
            v += dv


@njit(cache=True)
def _draw(points, faces, colors, ids, focal, near, light, rgb, depth, labels):
    clipped = np.empty((4, 3))
    color = np.empty(3, dtype=np.uint8)
    for f in range(len(faces)):
        i, j, k = faces[f]
        a, b, c = points[i], points[j], points[k]
        if max(a[2], b[2], c[2]) < near:
            continue
        # Double-sided shading supports open and folded cloth.
        ab = b[0] - a[0], b[1] - a[1], b[2] - a[2]
        ac = c[0] - a[0], c[1] - a[1], c[2] - a[2]
        normal = _cross(ab, ac)
        length = np.sqrt(_dot(normal, normal))
        if length < 1.0e-15:
            continue
        label = 1
        if colors is not None:
            sign = -1.0 if _dot(normal, a) > 0.0 else 1.0
            brightness = 0.71 + 0.34 * max(0.0, sign * _dot(normal, light) / length)
            for channel in range(3):
                color[channel] = min(255.0, brightness * colors[f, channel] + 0.5)
            label = ids[f]
        if min(a[2], b[2], c[2]) >= near:
            _triangle(a, b, c, focal, color, label, rgb, depth, labels)
            continue
        # Clip the polygon against the near plane before dividing by depth.
        count = 0
        p = c
        for idx in faces[f]:
            q = points[idx]
            if (p[2] < near) != (q[2] < near):
                t = (near - p[2]) / (q[2] - p[2])
                for ch in range(3):
                    clipped[count, ch] = p[ch] + t * (q[ch] - p[ch])
                count += 1
            if q[2] >= near:
                clipped[count] = q
                count += 1
            p = q
        for m in range(2, count):
            _triangle(
                clipped[0], clipped[m - 1], clipped[m], focal, color, label, rgb, depth, labels
            )


def _unit(vector):
    magnitude = np.linalg.norm(vector)
    if not np.isfinite(magnitude) or magnitude < 1e-12:
        raise ValueError("Invalid camera axis or light direction")
    return vector / magnitude


def camera_ticks(steps, control_hz, camera_hz):
    """Sample nearest control ticks without drift. Include reset and terminal exactly once."""
    if (
        any(type(n) is not int or n <= 0 for n in (steps, control_hz, camera_hz))
        or camera_hz > control_hz
    ):
        raise ValueError("Expected positive integer steps and rates, camera at most control rate")
    # Round half ticks up. Include a final partial interval when the trial ends early.
    ticks = [
        (2 * i * control_hz + camera_hz) // (2 * camera_hz)
        for i in range(steps * camera_hz // control_hz + 1)
    ]
    if ticks[-1] != steps:
        ticks.append(steps)
    return ticks


class Pinhole:
    """World-space camera. Depth is positive optical-axis distance in metres."""

    def __init__(
        self,
        width,
        height,
        eye,
        target,
        *,
        up=(0.0, 0.0, 1.0),
        fovy=42.0,
        near=0.005,
        light=(0.45, -0.4, 1.0),
        lighting="flat",
    ):
        if (
            not all(isinstance(n, int) and n > 0 for n in (width, height))
            or not 0 < fovy < 179
            or not 0 < near < np.inf
        ):
            raise ValueError("Invalid camera intrinsics")
        if lighting not in ("flat", "studio"):
            raise ValueError("Expected flat or studio lighting")
        self.lighting = lighting
        self.width, self.height, self.near = width, height, near
        self.eye = _array(eye, (3,)).copy()
        forward = _unit(_array(target, (3,)) - self.eye)
        right = _unit(np.cross(forward, _array(up, (3,))))
        self.basis = np.stack((right, np.cross(forward, right), forward))
        self.focal = 0.5 * height / np.tan(np.radians(fovy) * 0.5)
        self.center = np.array([(width - 1) * 0.5, (height - 1) * 0.5])
        self.light = self.basis @ _unit(_array(light, (3,)))

    def calibration(self, parent_to_world=None):
        """Resolve this local lens against the current rigid link, site or world frame.

        The returned pose maps camera coordinates (right, down, forward) to world
        metres. Pixel centers are integers and depth is along the optical axis.
        """
        parent = np.eye(4) if parent_to_world is None else _array(parent_to_world, (4, 4))
        rotation = parent[:3, :3]
        if (
            not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=1e-7)
            or np.linalg.det(rotation) < 0
            or not np.allclose(parent[3], (0, 0, 0, 1), rtol=0, atol=1e-9)
        ):
            raise ValueError("Expected a right-handed rigid camera parent")
        local = np.eye(4)
        local[:3, :3], local[:3, 3] = self.basis.T, self.eye
        cx, cy = self.center
        return {
            "width": self.width,
            "height": self.height,
            "K": [[self.focal, 0, cx], [0, self.focal, cy], [0, 0, 1]],
            "camera_to_world_cv": (parent @ local).tolist(),
            "near_clip_m": self.near,
        }

    def project(self, points):
        """Return pixel x, pixel y and axial depth for visible-side world points."""
        p = np.asarray(points, dtype=float)
        if p.ndim < 1 or p.shape[-1] != 3:
            raise ValueError("Expected world coordinates with three components")
        cam = (p - self.eye) @ self.basis.T
        if not np.isfinite(cam).all() or np.any(cam[..., 2] < self.near):
            raise ValueError("Point outside the camera near plane")
        return np.concatenate(
            (self.center + self.focal * cam[..., :2] / cam[..., 2:], cam[..., 2:]), axis=-1
        )

    def unproject(self, pixels):
        """Convert triples of pixel x, pixel y and positive axial depth to world coordinates."""
        p = np.asarray(pixels, dtype=float)
        if p.ndim < 1 or p.shape[-1] != 3 or not np.isfinite(p).all() or np.any(p[..., 2] <= 0):
            raise ValueError("Expected finite pixel coordinates with positive depth")
        rays = (p[..., :2] - self.center) / self.focal
        return np.concatenate((rays * p[..., 2:], p[..., 2:]), axis=-1) @ self.basis + self.eye

    def check_support(self, depth, center, half_extents, *, yaw=0.0, tolerance=0.003):
        """Test a horizontal rectangle against one axial depth frame.

        Center is the proposed bottom face in world metres. Check pixels
        inside its projection plus the closest pixels to all four corners.
        Return 'clear', 'lower', 'obstructed' or 'unknown'. A clear result
        describes visible geometry only. It cannot establish load capacity.
        """
        z = np.asarray(depth, dtype=float)
        center = _array(center, (3,))
        half = _array(half_extents, (2,))
        if (
            z.shape != (self.height, self.width)
            or not np.isfinite(yaw)
            or not 0 <= tolerance < np.inf
            or np.min(half) <= 0
        ):
            raise ValueError("Invalid footprint or depth input")
        c, s = np.cos(yaw), np.sin(yaw)
        axes = np.array([[c, s, 0.0], [-s, c, 0.0]]) * half[:, None]
        corners = center + np.array([[-1, -1], [-1, 1], [1, 1], [1, -1]]) @ axes
        if ((corners - self.eye) @ self.basis[2] < self.near).any():
            return "unknown"
        uv = self.project(corners)[:, :2]
        if (uv < 0).any() or (uv > [self.width - 1, self.height - 1]).any():
            return "unknown"
        edges = uv - np.roll(uv, -1, axis=0)
        lengths = np.linalg.norm(edges, axis=1)
        if min(lengths) < 2:
            return "unknown"
        normals = edges[:, ::-1] * [1, -1] / lengths[:, None]
        if np.ptp(uv @ normals.T, axis=0).min() < 2:
            return "unknown"
        mask = self._coverage(corners, np.array([[0, 1, 2], [0, 2, 3]], np.int32))
        x, y = np.rint(uv).astype(int).T
        mask[y, x] = 1
        y, x = np.nonzero(mask)
        values = z[y, x]
        if not np.isfinite(values).all() or (values < self.near).any():
            return "unknown"
        observed = self.unproject(np.column_stack((x, y, values)))
        diff = observed[:, 2] - center[2]
        if (diff < -tolerance).any():
            return "lower"
        if (diff > tolerance).any():
            return "obstructed"
        return "clear"

    def _coverage(self, vertices, faces):
        """Silhouette of prevalidated geometry. Planar shadows need no color or depth."""
        mask = np.zeros((self.height, self.width), np.uint8)
        _draw(
            (vertices - self.eye) @ self.basis.T,
            faces,
            None,
            None,
            self.focal,
            self.near,
            self.light,
            None,
            None,
            mask,
        )
        return mask

    def render(self, vertices, faces, colors, instances, *, samples=1, materials=None):
        """Rasterize indexed triangles with per-face RGB and positive instance IDs.

        Background has zero depth and ID. With samples=3 the center ray supplies
        geometry and a 3 by 3 box filter supplies RGB. In studio lighting,
        materials maps instance IDs to "wood", "metal" or "matte" finishes.
        """
        v = np.asarray(vertices, dtype=float)
        f = np.asarray(faces)
        rgb = np.asarray(colors)
        ids = np.asarray(instances)
        if (
            v.ndim != 2
            or v.shape[1] != 3
            or not np.isfinite(v).all()
            or f.ndim != 2
            or f.shape[1] != 3
            or f.dtype.kind not in "iu"
            or np.any(f < 0)
            or np.any(f >= len(v))
            or rgb.shape != (len(f), 3)
            or rgb.dtype != np.uint8
            or ids.shape != (len(f),)
            or ids.dtype.kind not in "iu"
            or np.any(ids <= 0)
            or np.any(ids > 65535)
            or type(samples) is not int
            or samples not in (1, 3)
        ):
            raise ValueError("Invalid triangle geometry, colors, labels or sampling")
        h, w = self.height, self.width
        shape = (h * samples, w * samples)
        image = np.full((*shape, 3), 32, dtype=np.uint8)
        depth = np.full(shape, np.inf)
        studio = self.lighting == "studio"
        # Retain the winning triangle for shading without changing the depth test.
        labels = np.zeros(shape, np.int32 if studio else np.uint16)
        face_ids = np.arange(1, len(f) + 1, dtype=np.int32) if studio else ids
        _draw(
            (v - self.eye) @ self.basis.T,
            np.ascontiguousarray(f, dtype=np.int32),
            rgb,
            face_ids,
            self.focal * samples,
            self.near,
            self.light,
            image,
            depth,
            labels,
        )
        if studio:
            from ._studio import shade

            shade(self, samples, v, f, rgb, ids, materials, labels, depth, image)
            labels = np.concatenate(([0], ids)).astype(np.uint16)[labels]
        if samples == 3:
            image = (
                (image.reshape(h, 3, w, 3, 3).sum(axis=(1, 3), dtype=np.uint16) + 4) // 9
            ).astype(np.uint8)
            depth = depth[1::3, 1::3]
            labels = labels[1::3, 1::3].copy()
        depth[~np.isfinite(depth)] = 0.0
        return Frame(image, depth.astype(np.float32), labels)
