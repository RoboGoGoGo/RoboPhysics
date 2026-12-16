"""Rigid contact, constrained transmissions and a free URDF arm."""

from pathlib import Path

import numpy as np
from PIL import ImageDraw

from robophysics._geometry import _Geometry
from robophysics.arm import dynamics, rollout
from robophysics.fixture import Fixture, Gear
from robophysics.rigid import Body, step_bodies
from robophysics.scene import Fixed
from robophysics.urdf import load_urdf

from .view import BLUE, GOLD, INK, RED, STEEL, TEAL, WHITE, H, Stage, W, backdrop, label


def dominoes():
    blocks = [
        Body(0.1, [i * 0.048, 0, 0.06], half_extents=(0.009, 0.035, 0.06), friction=0.8)
        for i in range(11)
    ]
    blocks[0].angular_momentum[1] = blocks[0].inertia[1] * 8
    blocks[0].velocity[0] = 0.48
    view = Stage((0.64, -0.93, 0.52), (0.31, 0, 0.048), 20, 0.05)
    for i in range(91):
        if i:
            for _ in range(10):
                step_bodies(blocks, 0.001, floor=0, floor_friction=0.8, iterations=28)
        g = _Geometry()
        fallen = 0
        for b in blocks:
            tipped = b.rotation[2, 2] < np.cos(np.pi / 6)
            fallen += int(tipped)
            g.box(1, b.position, b.half, RED if tipped else TEAL, b.rotation)
            # A contrasting inlay tracks the upper edge as each block rotates.
            g.box(
                1,
                b.position + b.rotation[:, 2] * 0.045,
                (0.0091, 0.0351, 0.0025),
                WHITE,
                b.rotation,
            )
        yield view.render(g), f"{fallen} / 11 past 30°"
    assert fallen == len(blocks)


def friction():
    coefficients = [0.2, 0.35, 0.65]
    bodies = [
        Body(0.2, [0, y, 0.024], half_extents=(0.041, 0.035, 0.024), friction=mu**2)
        for y, mu in zip((0.09, 0, -0.09), coefficients, strict=True)
    ]
    for b in bodies:
        b.velocity[0] = 1.4
    view = Stage((0.30, -0.57, 1.16), (0.195, 0, 0.03), 18, 0.05)
    for i in range(81):
        if i:
            for _ in range(10):
                step_bodies(bodies, 0.001, floor=0, floor_friction=1)
        g = _Geometry()
        for b, color in zip(bodies, (TEAL, GOLD, RED), strict=True):
            x, y, _ = b.position
            if x > 0.0001:
                g.box(1, (x / 2, y, 0), (x / 2, 0.006, 0.0001), color)
            g.box(1, b.position, b.half, color, b.rotation)
            g.box(
                1, b.position + b.rotation[:, 2] * 0.024, (0.002, 0.035, 0.0002), WHITE, b.rotation
            )
        image = view.render(g)
        for b, mu in zip(bodies, coefficients, strict=True):
            x, y, _ = view.lens.project([-0.059, b.position[1], 0.02])
            label(ImageDraw.Draw(image), (x, y), f"μ = {mu:.2f}", WHITE, 28, "rm")
        yield image, f"{i * 10} ms"
    distances = [b.position[0] for b in bodies]
    np.testing.assert_allclose(distances, 1.4**2 / (2 * 9.81 * np.array(coefficients)), atol=0.002)
    print("Stopping distances (m)", distances)


def gears():
    teeth = (24, 12, 18)
    centers = [(0.0, 0.0, 0.025), (0.18, 0.0, 0.025), (0.33, 0.0, 0.025)]
    rotors = [
        Fixture([Fixed(p, radius=n * 0.005)], [1], (0, 0, 1), (-100, 100), pivot=p, damping=0.002)
        for n, p in zip(teeth, centers, strict=True)
    ]
    train = [Gear(0, 1, -2), Gear(1, 2, -2 / 3)]
    view = Stage((0.21, -0.42, 0.79), (0.15, 0, 0.025), 21, 0.04)
    for i in range(91):
        if i:
            for _ in range(40):
                rotors[0].effort = 0.07 if i < 40 else -0.09
                step_bodies([], 0.001, fixtures=rotors, gears=train)
        a, b, c = (r.q for r in rotors)
        np.testing.assert_allclose([b, c], [-2 * a, 4 * a / 3], atol=1e-10)
        g = _Geometry()
        for j, (rotor, n, color) in enumerate(zip(rotors, teeth, (TEAL, GOLD, BLUE), strict=True)):
            p = np.array(centers[j])
            r = 0.005 * n
            # Teeth illustrate the kinematic ratio. The solver couples hinge coordinates.
            g.spindle(
                1, p - [0, 0, 0.013], p + [0, 0, 0.013], [(0, r - 0.007), (1, r - 0.007)], color, 64
            )
            for k in range(n):
                angle = rotor.q + (k + (0.5 if j == 1 else 0)) * 2 * np.pi / n
                u, v = np.cos(angle), np.sin(angle)
                R = np.array([[u, -v, 0], [v, u, 0], [0, 0, 1]])
                g.box(1, p + R[:, 0] * (r - 0.0015), [0.007, 0.006, 0.0128], color, R)
                if k == 0:
                    g.box(
                        1,
                        p + R[:, 0] * (0.65 * r) + [0, 0, 0.013],
                        (0.22 * r, 0.004, 0.001),
                        WHITE,
                        R,
                    )
                elif k % (n // 6) == 0:
                    q = p + R[:, 0] * (0.64 * r)
                    g.spindle(
                        1,
                        q + [0, 0, 0.013],
                        q + [0, 0, 0.0135],
                        [(0, 0.14 * r), (1, 0.14 * r)],
                        INK,
                    )
            g.spindle(1, p, p + [0, 0, 0.022], [(0, 0.024), (1, 0.021)], STEEL)
            g.spindle(1, p + [0, 0, 0.022], p + [0, 0, 0.025], [(0, 0.012), (1, 0.012)], WHITE, 6)
        yield view.render(g), f"{rotors[0].v:+.1f} rad/s input"


def pendulum():
    model = load_urdf(Path(__file__).resolve().parents[2] / "benchmarks/validation/two_link.urdf")
    initial = np.array([[2.4, 0.5], [2.4, 0.5 + np.deg2rad(1)]])
    states = rollout(model.arm, initial, np.zeros_like(initial), np.zeros((2, 9000, 2)), 0.0005)
    trails = [[], []]
    origin = np.array([W / 2, H / 2])

    def screen(p):
        return tuple(origin + p[[0, 2]] * [341, -341])

    for i in range(101):
        canvas = backdrop()
        draw = ImageDraw.Draw(canvas)
        for r in (68, 136, 204):
            draw.ellipse((*list(origin - r), *list(origin + r)), outline=(47, 67, 89), width=2)
        tips = []
        for j, color in enumerate((GOLD, TEAL)):
            # Trace ten solver samples per rendered pose to resolve fast swings.
            angles = states[j, 90 * (i - 1) + 8 : 90 * i : 9, 0] if i else [initial[j]]
            for q in angles:
                _, _, pos, rot = dynamics(model.arm, q, np.zeros(2))
                end = pos[-1] - 0.30 * rot[-1, :, 2]
                trails[j].append(screen(end))
            tips.append(end)
            tip = trails[j][-1]
            for k in range(max(1, i * 10 - 500), i * 10 + 1):
                fade = 1 - (i * 10 - k) / 550
                draw.line(
                    trails[j][k - 1 : k + 1], tuple(int(24 + fade * (c - 24)) for c in color), 4
                )
            draw.line([tuple(origin), screen(pos[-1]), tip], color, width=12, joint="curve")
            for x, y in (screen(pos[-1]), tip):
                draw.ellipse((x - 14, y - 14, x + 14, y + 14), color, WHITE, 3)
        x, y = origin
        draw.ellipse((x - 16, y - 16, x + 16, y + 16), STEEL, WHITE, 4)
        label(draw, (48, 50), "1° offset", GOLD, 30, "lm")
        yield canvas, f"Tips {100 * np.linalg.norm(tips[0] - tips[1]):.1f} cm apart"
