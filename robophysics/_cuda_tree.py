"""Level-order dynamics for CUDA batches of independent robot trees."""

import numpy as np
import torch

from ._batch_arm import _inverse, mv, rotation


def _cross(a, b):
    return torch.linalg.cross(a, b)


class TreePlan:
    """Parent indices and link paths stay fixed as robot configurations change."""

    def __init__(self, s, joint_roots):
        arm = s.arm
        array = s.batch._array
        count = len(arm.mass)
        depth = np.zeros(count, dtype=np.int64)
        paths = np.zeros((count, s.n), dtype=bool)
        for i in range(1, count):
            parent, joint = arm.parent[i], arm.joint[i]
            depth[i] = depth[parent] + 1
            paths[i] = paths[parent]
            if joint >= 0:
                paths[i, joint] = True
        self.levels = []
        for level in range(1, int(depth.max()) + 1):
            links = np.flatnonzero(depth == level)
            j = arm.joint[links]
            slide = (j >= 0) & arm.slide[j]
            hinge = (j >= 0) & ~slide
            axis = arm.axis[j] * (j >= 0)[:, None]
            self.levels.append(
                tuple(
                    array(a)
                    for a in (
                        links,
                        arm.parent[links],
                        arm.offset[links],
                        arm.rotation[links],
                        j.clip(min=0),
                        axis,
                        slide,
                        hinge,
                    )
                )
            )
        self.joints = array(np.flatnonzero(arm.joint >= 0)[np.argsort(arm.joint[arm.joint >= 0])])
        self.slide = array(arm.slide)
        self.com = array(arm.com[1:])
        self.mass = array(arm.mass[1:])
        self.inertia = array(arm.inertia[1:])
        self.links = array(np.array([p.body for p in s.world._spheres], dtype=np.int64))
        self.offset = array(np.array([p.center for p in s.world._spheres]).reshape(-1, 3))
        self.ancestors = array(
            np.concatenate((paths[1:], paths[[p.body for p in s.world._spheres]]))
        )
        self.count = count
        # A joint and its descendants form an independent inverse mass
        # block until contacts couple them. Invert equal sizes together.
        sizes = np.bincount(joint_roots)
        self.blocks = []
        for width in np.unique(sizes):
            indices = np.stack(
                [np.flatnonzero(joint_roots == i) for i in np.flatnonzero(sizes == width)]
            )
            self.blocks.append((array(indices), array(np.eye(width))))

    def inverse(self, s, mass):
        inv = torch.zeros_like(mass)
        for ids, identity in self.blocks:
            width = len(identity)
            region = (slice(None), ids[:, :, None], ids[:, None, :])
            block = mass[region]
            if width == 1:
                s.batch._bad |= (block <= 0).flatten(1).any(1)
                result = block.reciprocal()
            else:
                result = _inverse(s, block, identity)
            inv[region] = result
        return inv

    def advance(self, s, x):
        q, v = x[None, "arm.q"], x[None, "arm.v"]
        pos = q.new_zeros((len(q), self.count, 3))
        orient = q.new_zeros((len(q), self.count, 3, 3))
        orient[:, 0] = s.identity
        omega, alpha, accel, axes = (torch.zeros_like(pos) for _ in range(4))
        accel[:, 0] = -s.gravity
        for ids, parent, offset, frame, j, axis, slide, hinge in self.levels:
            rot = orient[:, parent]
            base = rot @ frame
            direction = mv(base, axis)
            axes[:, ids] = direction
            shift = mv(rot, offset) + (q[:, j] * slide)[..., None] * direction
            pos[:, ids] = pos[:, parent] + shift
            orient[:, ids] = base @ rotation(torch, s.identity, axis, q[:, j] * hinge)
            w, dw = omega[:, parent], alpha[:, parent]
            relative = (v[:, j] * hinge)[..., None] * direction
            omega[:, ids] = w + relative
            alpha[:, ids] = dw + _cross(w, relative)
            accel[:, ids] = (
                accel[:, parent]
                + 2 * (v[:, j] * slide)[..., None] * _cross(w, direction)
                + _cross(dw, shift)
                + _cross(w, _cross(w, shift))
            )

        frame = orient[:, 1:]
        com = mv(frame, self.com)
        inertia = frame @ self.inertia @ frame.transpose(-1, -2)
        w, dw = omega[:, 1:], alpha[:, 1:]
        mass = self.mass
        if s.batch._link_density is not None:
            density = s.batch._link_density
            mass = mass * density
            inertia = inertia * density[..., None, None]
        force = mass[..., None] * (accel[:, 1:] + _cross(dw, com) + _cross(w, _cross(w, com)))
        moment = mv(inertia, dw) + _cross(w, mv(inertia, w))

        probes = pos[:, self.links] + mv(orient[:, self.links], self.offset)
        points = torch.cat((pos[:, 1:] + com, probes), 1)
        direction = axes[:, self.joints]
        arm = points[:, :, None, :] - pos[:, None, self.joints, :]
        lin = torch.where(self.slide[:, None], direction[:, None], _cross(direction[:, None], arm))
        lin = (lin * self.ancestors[..., None]).transpose(-1, -2)
        ang = (direction[:, None] * (self.ancestors & ~self.slide)[..., None]).transpose(-1, -2)
        split = self.count - 1
        self.probes = (probes, lin[:, split:], ang[:, split:])
        linear, angular = lin[:, :split], ang[:, :split]
        lt = linear.flatten(1, 2).transpose(1, 2)
        at = angular.flatten(1, 2).transpose(1, 2)
        joint_mass = (
            s.identity_arm * s.armature
            + lt @ (mass[..., None, None] * linear).flatten(1, 2)
            + at @ (inertia @ angular).flatten(1, 2)
        )
        bias = s.damping * v + mv(lt, force.flatten(1)) + mv(at, moment.flatten(1))
        inv = self.inverse(s, joint_mass)
        speed = v + s.dt * mv(inv, x[None, "arm.effort"] - bias)
        return inv, speed
