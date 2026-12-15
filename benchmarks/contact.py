"""Measure load, deflection, penetration and cost under force-driven indentation."""

import argparse
import json
from time import perf_counter

import numpy as np

from robophysics.arm import dynamics
from robophysics.articulation import Articulation
from robophysics.contact import Sphere, _closest, point_jacobian, step
from robophysics.panda import Panda
from robophysics.sheet import Material, Sheet


def panel(n, center, warm_start=0.0):
    axis = np.linspace(-0.1, 0.1, n)
    x, y = np.meshgrid(axis, axis)
    points = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size))) + center
    faces = []
    for i in range(n - 1):
        for j in range(n - 1):
            a = n * i + j
            faces.extend([(a, a + 1, a + n), (a + 1, a + n + 1, a + n)])
    sheet = Sheet(points, faces, Material(0.25, 0.001, 1500.0, 0.001), warm_start=warm_start)
    sheet.pinned[:] = (np.maximum(abs(x), abs(y)) == 0.1).ravel()
    return sheet


def trial(arm, initial, body, n, duration, dt, iterations, warm_start=0.0):
    q = initial.copy()
    v = np.zeros_like(q)
    _, bias, origins, rotations = dynamics(arm, q, v)
    sphere = Sphere(body, (0.0, 0.0, 0.0), 0.015)
    start = origins[body].copy()
    J = point_jacobian(arm, origins, rotations, body, start)
    sheet = panel(n, start - [0.0, 0.0, sphere.radius + 0.0005], warm_start)
    level = sheet.x[0, 2]
    steps = round(duration / dt)
    if not steps or np.linalg.norm(J[2]) < 1e-6:
        raise ValueError("Choose a movable link and nonzero interval")
    impulse = 0.0
    max_deflection = 0.0
    errors = []
    begin = perf_counter()
    for i in range(steps):
        # Same initial gravity compensation and smooth downward load at all resolutions.
        load = 2 * np.sin(np.pi * (i + 0.5) / steps) ** 2
        effort = bias - J[2] * load
        q, v, contacts = step(arm, q, v, effort, dt, sheet, [sphere], iterations=iterations)
        impulse -= sum(c.impulse[2] for c in contacts)
        max_deflection = max(max_deflection, level - sheet.x[:, 2].min())
        _, _, poses, _ = dynamics(arm, q, v)
        # Orthogonally project the sphere onto each potential contact triangle.
        center = poses[body]
        for contact in contacts:
            t = sheet.x[sheet.faces[contact.face]]
            distance = np.linalg.norm(_closest(t, center) @ t - center)
            errors.append(max(sphere.radius + 0.0005 - distance, 0.0))
    elapsed = perf_counter() - begin
    if not errors or not np.isfinite(sheet.x).all():
        raise RuntimeError("No contact or invalid state")
    return {
        "vertices": n * n,
        "triangles": len(sheet.faces),
        "iterations": iterations,
        "warm_start": warm_start,
        "dt": dt,
        "steps": steps,
        "steps_s": round(steps / elapsed, 1),
        "impulse_Ns": impulse,
        "max_deflection_m": max_deflection,
        "active_face_penetration_m": max(errors),
        "final_joint_displacement": np.linalg.norm(q - initial),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("xml", nargs="?", help="Explicit fixed-base arm XML. Defaults to built-in Panda.")
    p.add_argument("--body", default="right_hand")
    p.add_argument("--n", type=int, default=12)
    p.add_argument("--duration", type=float, default=0.1)
    p.add_argument("--iterations", type=int, nargs="+", default=[4, 12])
    p.add_argument("--dt", type=float, nargs="+", default=[0.001, 0.0005])
    p.add_argument("--warm-start", type=float, default=0.0)
    args = p.parse_args()
    model = Articulation.from_mjcf(args.xml) if args.xml else Panda().articulation
    # Isolate indentation from initial sag and avoid a preload transient.
    arm = model.arm._replace(gravity=np.zeros(3))
    q = model.limits.mean(axis=1)
    body = model.body_names.index(args.body)
    trial(arm, q, body, args.n, 0.003, 0.001, 4, args.warm_start)
    for dt in args.dt:
        for iterations in args.iterations:
            print(
                json.dumps(
                    trial(arm, q, body, args.n, args.duration, dt, iterations, args.warm_start)
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
