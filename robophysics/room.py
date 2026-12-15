"""Load collision geometry from a numeric RoboScenario room snapshot."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .arm import _array
from .mesh import TriangleMesh
from .scene import Fixed, StaticScene


@dataclass(frozen=True)
class Room:
    scene: StaticScene
    geometry_ids: tuple[int, ...]
    approximated: tuple[int, ...]
    movable: tuple[int, ...]
    discarded_faces: int = 0


def load_room(
    path,
    *,
    origin=(0.0, 0.0, 0.0),
    yaw=0.0,
    freeze=False,
    approximate=False,
    friction=0.5,
    triangles=False,
):
    """Read a numeric NPZ without loading textures, pickles or a simulator.

    origin and yaw are the robot base pose in the source world. Movable
    geometry is excluded unless freeze is set. Mesh bounds, capsules,
    ellipsoids and cylinders require explicit box approximation. Set
    triangles=True to retain the actual mesh surfaces instead of bounds.
    """
    origin = _array(origin, (3,))
    if not np.isfinite(yaw):
        raise ValueError("Invalid base yaw")
    c, s = np.cos(yaw), np.sin(yaw)
    base = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    shapes, indices, proxies, movable = [], [], [], []
    discarded = 0
    with np.load(Path(path), allow_pickle=False) as f:
        kinds = f["geom_type"]
        size = f["geom_size"]
        owners = f["geom_bodyid"]
        parents = f["body_parentid"]
        joints = f["body_jntnum"]
        names = f["geom_names"]
        pos = f["geom_xpos"]
        rot = f["geom_xmat"].reshape(-1, 3, 3)
        active = (f["geom_contype"] != 0) | (f["geom_conaffinity"] != 0)
        n = len(kinds)
        if not (
            len(parents) > 0
            and parents[0] == 0
            and parents.shape == joints.shape
            and owners.dtype.kind in "iu"
            and parents.dtype.kind in "iu"
            and np.all((owners >= 0) & (owners < len(parents)))
            and active.shape == names.shape == owners.shape == kinds.shape == (n,)
            and size.shape == pos.shape == (n, 3)
            and rot.shape == (n, 3, 3)
        ):
            raise ValueError("Invalid room arrays")
        moves = joints > 0
        for i in range(1, len(parents)):
            if not 0 <= parents[i] < i:
                raise ValueError("Invalid body tree")
            moves[i] |= moves[parents[i]]
        mesh = None
        surfaces = None
        bounds = {}
        for raw in np.flatnonzero(active):
            i = int(raw)
            if moves[owners[i]]:
                movable.append(i)
                if not freeze:
                    continue
            k = kinds[i]
            xyz = pos[i]
            half = None
            radius = None
            if k == 6:
                half = size[i]
            elif k == 2:
                radius = size[i, 0]
            elif triangles and k == 7:
                if surfaces is None:
                    surfaces = tuple(
                        f[key]
                        for key in (
                            "geom_dataid",
                            "mesh_vertadr",
                            "mesh_vertnum",
                            "mesh_vert",
                            "mesh_faceadr",
                            "mesh_facenum",
                            "mesh_face",
                        )
                    )
                ids, starts, counts, verts, first, sizes, facets = surfaces
                j = ids[i]
                if (
                    ids.dtype.kind not in "iu"
                    or j < 0
                    or j >= len(starts)
                    or starts.shape != counts.shape
                    or first.shape != starts.shape
                    or sizes.shape != first.shape
                ):
                    raise ValueError(f"Invalid mesh ID for geometry {i}")
                v0, nv = int(starts[j]), int(counts[j])
                f0, nf = int(first[j]), int(sizes[j])
                if (
                    min(v0, f0) < 0
                    or nv < 3
                    or nf < 1
                    or v0 + nv > len(verts)
                    or f0 + nf > len(facets)
                ):
                    raise ValueError(f"Invalid mesh range for geometry {i}")
                v = verts[v0 : v0 + nv].astype(float)
                faces = facets[f0 : f0 + nf]
                if (
                    v.shape != (nv, 3)
                    or faces.shape != (nf, 3)
                    or faces.dtype.kind not in "iu"
                    or faces.min() < 0
                    or faces.max() >= nv
                ):
                    raise ValueError(f"Invalid mesh arrays for geometry {i}")
                a, b, c = v[faces].transpose(1, 0, 2)
                keep = np.linalg.norm(np.cross(b - a, c - a), axis=1) >= 1e-13
                discarded += int((~keep).sum())
                world = v @ (base @ rot[i]).T + base @ (xyz - origin)
                shapes.append(
                    TriangleMesh(
                        world, faces[keep], friction=friction, name=str(names[i]) or f"G{i}"
                    )
                )
                indices.append(i)
                continue
            elif approximate and k in (3, 4, 5, 7):
                proxies.append(i)
                if k == 7:
                    if mesh is None:
                        mesh = (
                            f["geom_dataid"],
                            f["mesh_vertadr"],
                            f["mesh_vertnum"],
                            f["mesh_vert"],
                        )
                    ids, starts, counts, vertices = mesh
                    j = ids[i]
                    if j < 0 or j >= len(starts):
                        raise ValueError(f"Invalid mesh ID for geometry {i}")
                    if j not in bounds:
                        a, count = int(starts[j]), int(counts[j])
                        if a < 0 or count < 1 or a + count > len(vertices):
                            raise ValueError(f"Invalid mesh range for geometry {i}")
                        v = vertices[a : a + count].astype(float)
                        lo, hi = v.min(axis=0), v.max(axis=0)
                        bounds[j] = ((lo + hi) / 2, np.maximum((hi - lo) / 2, 1e-6))
                    offset, half = bounds[j]
                    xyz = xyz + rot[i] @ offset
                elif k == 4:
                    half = size[i]
                else:
                    r, h = size[i, :2]
                    half = (r, r, h + r if k == 3 else h)
            else:
                raise ValueError(
                    f"Geometry {i} of type {k} needs a supported collider or explicit approximation"
                )
            shapes.append(
                Fixed(
                    base @ (xyz - origin),
                    rotation=base @ rot[i],
                    half_extents=half,
                    radius=radius,
                    friction=friction,
                    name=str(names[i]) or f"G{i}",
                )
            )
            indices.append(i)
    return Room(StaticScene(shapes), tuple(indices), tuple(proxies), tuple(movable), discarded)
