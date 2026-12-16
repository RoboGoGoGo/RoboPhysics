"""Moving meshes and liquid material points from the CPU solvers."""

import numpy as np
from numba import njit
from PIL import Image, ImageDraw

from robophysics._geometry import _Geometry
from robophysics.elastic import Elastic, SoftBody
from robophysics.flow import Current
from robophysics.liquid import Liquid
from robophysics.sheet import Material, Sheet

from .view import BLUE, GOLD, RED, STEEL, TEAL, WHITE, Stage, W, label


def beam():
    body = SoftBody.block([0.24, 0.06, 0.045], [16, 4, 3], Elastic(800, 80000, 250000))
    body.pinned[:] = body.x[:, 0] == 0
    tip = body.x[:, 0] == 0.24
    body.v[:, 2] = -1.4 * (body.x[:, 0] / 0.24) ** 1.6
    # Interior tetrahedron faces occur twice. Draw only the exposed skin.
    faces = body.cells[:, [[0, 1, 2], [1, 2, 3], [0, 2, 3], [0, 1, 3]]].reshape(-1, 3)
    faces, count = np.unique(np.sort(faces, axis=1), axis=0, return_counts=True)
    faces = faces[count == 1]
    levels = np.floor(body.rest[faces, 0].mean(1) / 0.015).astype(int)
    colors = np.array([TEAL, (45, 185, 189)])[levels % 2]
    colors[levels == 15] = GOLD
    view = Stage((0.35, -0.64, 0.18), (0.1, 0.03, 0.012), 19, 0.035, -0.12)
    for i in range(91):
        if i:
            for _ in range(100):
                body.step(0.00008, gravity=[0, 0, 0], forces=-2 * body.mass[:, None] * body.v)
        g = _Geometry()
        g.add(1, body.x, faces, TEAL)
        g.colors[-1] = colors.astype("uint8")
        g.box(2, (-0.02, 0.03, 0.022), (0.02, 0.048, 0.069), STEEL)
        for z in (-0.025, 0.07):
            g.spindle(2, [-0.02, -0.018, z], [-0.02, -0.022, z], [(0, 0.008), (1, 0.007)], WHITE, 6)
        displacement = (body.x[tip, 2] - body.rest[tip, 2]).mean()
        yield view.render(g), f"Tip {1000 * displacement:+.1f} mm"
    np.testing.assert_array_equal(body.x[body.pinned], body.rest[body.pinned])


def cloth():
    # A checked pattern follows the material coordinates, even inside folds.
    i, j = np.indices((25, 17)).reshape(2, -1)
    x = np.column_stack((0.02 * i, np.zeros_like(i), 0.42 - 0.02 * j))
    k = (i * 17 + j)[(i < 24) & (j < 16)]
    faces = (k[:, None, None] + np.array([[0, 1, 17], [1, 18, 17]])).reshape(-1, 3)
    cloth = Sheet(x, faces, Material(0.14, 0.0004, 900, 0.00008))
    cloth.pinned[:] = (j == 0) & (i % 8 == 0)
    colors = np.array([BLUE, (160, 215, 255)])[((i[faces].min(1) // 3 + j[faces].min(1) // 4) % 2)]
    colors[j[faces].min(1) == 15] = GOLD
    view = Stage((1.11, -1.16, 0.70), (0.245, 0.05, 0.27), 21, 0.08)
    for frame in range(101):
        speed = 4.5 if 6 <= frame < 44 else 0
        if frame:
            air = Current(1.2, velocity=(0, speed, 0))
            for _ in range(15):
                cloth.step(0.001, fluid=air, iterations=6)
        g = _Geometry()
        g.add(1, cloth.x, faces, BLUE)
        g.colors[-1] = colors.astype("uint8")
        g.spindle(2, [-0.04, 0, 0.44], [0.52, 0, 0.44], [(0, 0.007), (1, 0.007)], STEEL)
        for p in cloth.x[cloth.pinned]:
            g.box(3, p + [0, 0, 0.01], [0.009, 0.009, 0.02], RED)
        yield view.render(g), f"Wind {speed:.1f} m/s"
    np.testing.assert_array_equal(cloth.x[cloth.pinned], cloth.targets[cloth.pinned])


@njit(cache=True)
def _points(canvas, projected, radius, speed):
    # Render small shaded spheres at the APIC material points with a depth buffer.
    depth = np.full(canvas.shape[:2], np.inf)
    for n in range(len(projected)):
        x, y, z = projected[n]
        r = radius / z
        m = min(speed[n] / 1.7, 1.0)
        for a in range(max(0, int(y - r)), min(canvas.shape[0], int(y + r) + 1)):
            for b in range(max(0, int(x - r)), min(canvas.shape[1], int(x + r) + 1)):
                u, v = (b - x) / r, (a - y) / r
                d = 1 - u * u - v * v
                if d <= 0:
                    continue
                w = np.sqrt(d)
                distance = z - 0.0033 * w
                if distance >= depth[a, b]:
                    continue
                depth[a, b] = distance
                light = 0.63 + 0.37 * max(0.0, 0.65 * w - 0.64 * v - 0.4 * u)
                canvas[a, b, 0] = light * (38 + 125 * m)
                canvas[a, b, 1] = light * (144 + 106 * m)
                canvas[a, b, 2] = light * (249 - 30 * m)


def wave():
    dx = 0.008
    points = (np.indices((16, 10, 32)).reshape(3, -1).T + 0.5) * dx / 2
    water = Liquid(points, (dx / 2) ** 3, (32, 5, 19), dx, bed_drag=0.05)
    view = Stage((0.21, -0.72, 0.145), (0.128, 0.02, 0.075), 15, 0.032)
    for i in range(101):
        if i:
            for _ in range(30):
                water.step(0.00012)
        pixels = np.array(view.base)
        _points(
            pixels,
            view.lens.project(water.x),
            0.0033 * view.lens.focal,
            np.linalg.norm(water.v, axis=1),
        )
        image = Image.fromarray(pixels)
        draw = ImageDraw.Draw(image)
        corners = view.lens.project([[0, 0, 0.152], [0, 0, 0], [0.256, 0, 0], [0.256, 0, 0.152]])
        draw.line([tuple(x[:2]) for x in corners], STEEL, width=5)
        label(draw, (W / 2, 44), "5,120 points", WHITE, 27, "mm")
        yield image, f"{3.6 * i:.1f} ms"
    assert np.isfinite(water.x).all() and water.x[:, 0].max() > 0.24
