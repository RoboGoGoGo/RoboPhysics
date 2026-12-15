"""Compare native ranging to dynamic support on surfaces sampled from room snapshots."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from robophysics.mesh import TriangleMesh
from robophysics.rigid import Body, step_bodies
from robophysics.room import load_room


def check(path, freeze, count, seed, triangles=False):
    t = perf_counter()
    room = load_room(path, approximate=True, freeze=freeze, triangles=triangles)
    scene = room.scene
    build = perf_counter() - t
    floor = scene.shapes[0]
    if isinstance(floor, TriangleMesh) or floor.half is None or abs(floor.rotation[2, 2]) < 0.99999:
        raise ValueError("First shape must be a horizontal floor box")
    rng = np.random.default_rng(seed)
    xy = rng.uniform(-1.0, 1.0, (8192, 2)) * (floor.half[:2] - 0.15) + floor.position[:2]
    origins = np.column_stack((xy, np.full(len(xy), 2.0)))
    down = [0.0, 0.0, -1.0]
    scene.raycast(origins[:2], down)
    times = []
    for _ in range(5):
        t = perf_counter()
        ranges, ids = scene.raycast(origins, down)
        times.append(perf_counter() - t)
    # Sample distinct flat faces with clearance for the entire vertical
    # sweep. Selection uses only the index and analytic box geometry.
    probes = []
    used = set()
    radius = 0.015
    for p, d, k in zip(origins, ranges, ids, strict=True):
        if k < 0 or k in used or d < 0.1:
            continue
        shape = scene.shapes[k]
        if isinstance(shape, TriangleMesh) or shape.half is None:
            continue
        axis = np.argmax(abs(shape.rotation[2]))
        if abs(shape.rotation[2, axis]) < 1 - 1e-10:
            continue
        surface = p + np.array([0.0, 0.0, -d])
        local = shape.rotation.T @ (surface - shape.position)
        if abs(local[axis] * shape.rotation[2, axis] - shape.half[axis]) > 1e-8:
            continue
        if np.min(np.delete(shape.half - abs(local), axis)) < radius:
            continue
        if scene.query(surface - [radius, radius, 1e-6], surface + [radius, radius, 0.08]) != [k]:
            continue
        used.add(k)
        probes.append((int(k), surface))
        if len(probes) >= count:
            break
    if not probes:
        raise ValueError("No isolated support faces found")
    rows = []
    for idx, surface in probes:
        ball = Body(0.1, surface + [0.0, 0.0, 0.06], radius=radius)
        for _ in range(160):
            hits = step_bodies([ball], 0.001, scene=scene, iterations=12)
        error = abs(ball.position[2] - surface[2] - radius)
        load = sum(float(h.impulse[2]) for h in hits if h.fixed == idx) / 0.001
        rows.append(
            {
                "source_id": room.geometry_ids[idx],
                "surface": surface.tolist(),
                "error_m": float(error),
                "load_N": load,
                "pass": bool(
                    error < 1e-6
                    and abs(load - 0.981) < 1e-5
                    and np.linalg.norm(ball.velocity) < 1e-5
                ),
            }
        )
    return {
        "shapes": len(scene.shapes),
        "triangles": len(scene._triangles),
        "discarded_faces": room.discarded_faces,
        "box_approximations": len(room.approximated),
        "movable": len(room.movable),
        "frozen": freeze,
        "build_s": build,
        "rays_per_s": int(len(ids) / np.median(times)),
        "tested": len(rows),
        "passed": sum(row["pass"] for row in rows),
        "probes": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--triangles", action="store_true")
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.count <= 0:
        parser.error("--count must be positive")
    failed = False
    for path in args.paths:
        report = check(path, args.freeze, args.count, args.seed, args.triangles)
        print(json.dumps({"room": path.parent.name, **report}, allow_nan=False), flush=True)
        failed |= report["passed"] != report["tested"]
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
