"""Map swept mesh features to point constraints on free bodies and robot links."""

import numpy as np

from . import _self_contact
from .contact import _add_row, _allocate_rows, _surface_jacobian
from .mesh import TriangleMesh


def prepare_mesh(
    arm, origins, rotations, body, center, rotation, mesh, offset, inv, dq, x, predicted, faces, w
):
    def jac(point):
        return _surface_jacobian(arm, origins, rotations, body, center, point)

    # A rigid velocity field is affine. Sample it at the frame and three
    # axes to predict all vertices without constructing a Jacobian per vertex.
    local = mesh.vertices @ rotation.T
    vertices = center + local
    linear = jac(center) @ dq
    spin = np.array([jac(center + e) @ dq - linear for e in np.eye(3)])
    target = vertices + linear + local @ spin
    lo = np.minimum(x, predicted).min(0) - offset - 1e-12
    hi = np.maximum(x, predicted).max(0) + offset + 1e-12
    above = (np.minimum(vertices, target) > hi)[mesh.faces].all(1)
    below = (np.maximum(vertices, target) < lo)[mesh.faces].all(1)
    facets = mesh.faces[~(above | below).any(1)]
    if not len(facets):
        return _allocate_rows(0, len(dq)), 0, faces
    ids, compact = np.unique(facets, return_inverse=True)
    cut = len(x)
    start = np.vstack((x, vertices[ids]))
    end = np.vstack((predicted, target[ids]))
    left, u = _self_contact.features(cut, faces, 0)
    right, v = _self_contact.features(len(ids), compact.reshape(-1, 3), cut)
    inward = None
    opened = isinstance(mesh, TriangleMesh)
    if offset == 0:
        inward = np.zeros_like(start)
        a, b, c = x[faces].transpose(1, 0, 2)
        np.add.at(inward, faces, np.cross(c - a, b - a)[:, None, :])
        if not opened:
            # Keep the full one-ring for normals at the cropped patch rim.
            normals = np.zeros_like(vertices)
            a, b, c = vertices[mesh.faces].transpose(1, 0, 2)
            np.add.at(normals, mesh.faces, np.cross(c - a, b - a)[:, None, :])
            inward[cut:] = normals[ids]
    nodes, weights, normals, _ = _self_contact.contacts(
        start,
        end,
        np.vstack((left, right)),
        np.r_[u, v],
        offset,
        len(left),
        inward,
        cut if opened else -1,
    )
    rows = _allocate_rows(len(nodes), len(dq))
    triangles = np.zeros((len(nodes), 3), dtype=np.int64)
    used = 0
    for i, (idx, coeff, normal) in enumerate(zip(nodes, weights, normals, strict=True)):
        # Each feature uses one, two or three vertices. Pad shorter features
        # with zero weight so the common surface projection handles all three.
        soft = idx < cut
        sign = 1 if soft[0] else -1
        normal = sign * normal
        point = abs(coeff[~soft]) @ start[idx[~soft]]
        ids = idx[soft]
        triangles[i, : len(ids)] = ids
        bary = np.zeros(3)
        bary[: len(ids)] = abs(coeff[soft])
        material_point = bary @ x[triangles[i]]
        gap = normal @ (material_point - point) - offset
        used = _add_row(rows, used, i, bary, normal, gap, jac(material_point), inv, w[triangles[i]])
    return rows, used, triangles
