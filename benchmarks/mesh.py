"""Check sphere entry into upright OBJ vessels, using native ranges and impulses."""

import argparse
import json

import numpy as np

from robophysics.mesh import TriangleMesh
from robophysics.rigid import Body, step_bodies
from robophysics.scene import StaticScene


def verify(path, dt):
    mesh = TriangleMesh.from_obj(path)
    scene = StaticScene([mesh])
    rim = mesh.vertices[:, 2].max()
    start = np.array([0.0, 0.0, rim + 0.05])
    down = np.array([0.0, 0.0, -1.0])
    radius = 0.008
    distance, _ = scene.raycast(start, down)
    hit = scene.sweep_sphere(start, radius, down)
    if not np.isfinite(distance) or hit is None:
        raise ValueError("Expected an upright vessel centered around the z axis in metres")
    b = Body(0.04, start, radius=radius)
    times = []
    impulse = 0.0
    steps = round(1.0 / dt)
    window = round(0.25 / dt)
    for i in range(steps):
        hits = step_bodies([b], dt, scene=scene)
        if hits and not times:
            times.append(i * dt)
        if i >= steps - window:
            impulse += sum(h.impulse[2] for h in hits)
    weight = b.mass * 9.81
    error = abs(impulse / (window * dt * weight) - 1)
    predicted = (np.sqrt(1 + 8 * hit[0] / (9.81 * dt**2)) - 1) * dt / 2
    inside = bool(start[2] - distance - radius < b.position[2] < rim - radius)
    return {
        "file": path.name,
        "faces": len(mesh.faces),
        "dt": dt,
        "ray_depth_below_rim_m": float(distance) - 0.05,
        "first_contact_s": times[0] if times else None,
        "predicted_contact_s": predicted,
        "final_center_m": b.position.tolist(),
        "mean_vertical_load_error": error,
        "pass": bool(inside and times and abs(times[0] - predicted) <= dt and error < 0.02),
    }


if __name__ == "__main__":
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("objects", nargs="+", type=Path)
    args = parser.parse_args()
    failed = False
    for path in args.objects:
        for dt in (0.002, 0.001):
            row = verify(path, dt)
            print(json.dumps(row, allow_nan=False), flush=True)
            failed |= not row["pass"]
    raise SystemExit(int(failed))
