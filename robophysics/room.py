"""Load collision geometry from a numeric RoboScenario room snapshot."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .arm import _array
from .scene import Fixed, StaticScene


@dataclass(frozen=True)
class Room:
    scene: StaticScene
    geometry_ids: tuple[int, ...]
    approximated: tuple[int, ...]
    movable: tuple[int, ...]


def load_room(
    path, *, origin=(0.0, 0.0, 0.0), yaw=0.0, freeze=False, approximate=False, friction=0.5
):
    """Read a numeric NPZ without loading textures, pickles or a simulator.

    origin and yaw are the robot base pose in the source world. Movable
    geometry is excluded unless freeze is set. Mesh bounds, capsules,
    ellipsoids and cylinders require explicit box approximation.
    """
    origin = _array(origin, (3,))
    if not np.isfinite(yaw):
        raise ValueError("Invalid base yaw")
    c, s = np.cos(yaw), np.sin(yaw)
    base = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    shapes, indices, proxies, movable = [], [], [], []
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
    return Room(StaticScene(shapes), tuple(indices), tuple(proxies), tuple(movable))
