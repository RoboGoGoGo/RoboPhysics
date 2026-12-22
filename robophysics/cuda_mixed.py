"""Batched robot tools and breakable particles coupled to a tetrahedral solid on CUDA."""

from types import SimpleNamespace

import numpy as np
import torch

from ._batch_arm import Tree, mv, prepare_arm, skew
from ._cuda_surface import Rows, project
from .bonded import batch_probes
from .cuda_elastic import CudaElastic
from .elastic import SoftBody
from .world import World


def _dot(a, b):
    return (a * b).sum(-1)


def _closest(tri, p, eye):
    """Clamped barycentric projection, including triangle edge regions."""
    a, b, c = tri.unbind(-2)
    e, f = b - a, c - a
    n = torch.linalg.cross(e, f)
    det = _dot(n, n).clamp_min(1e-26)
    u = _dot(torch.linalg.cross(p - a, f), n) / det
    v = _dot(torch.linalg.cross(e, p - a), n) / det
    plane = torch.stack((1 - u - v, u, v), -1)
    edges = tri.roll(-1, -2) - tri
    d = p.unsqueeze(-2) - tri
    t = (_dot(d, edges) / _dot(edges, edges).clamp_min(1e-26)).clamp(0, 1)
    residual = d - t[..., None] * edges
    nearest = _dot(residual, residual).argmin(-1)
    edge = eye[nearest]
    part = edge * t
    weights = edge - part + part.roll(1, -1)
    return torch.where((plane >= 0).all(-1, keepdim=True), plane, weights)


class CudaMixed(CudaElastic):
    """One solid in contact with an articulated arm, a particle network or both."""

    def __init__(
        self, world, worlds, *, precision="float64", device="cuda", fragment_capacity=None
    ):
        if (
            not isinstance(world, World)
            or world._continuum is None
            or (world._network is None and not world._spheres)
        ):
            raise ValueError("Expected a soft solid with robot probes or particles")
        m = world._continuum
        if (
            len(m.surfaces) != 1
            or m.liquid is not None
            or world._bodies
            or world._machine.fixtures
            or world._free_root
            or world._drive is not None
            or world._motor is not None
            or world._surface_tools
            or world._cups
            or any(s.radius is None for s in world._spheres)
            or (world._arm is not None and not world._spheres)
            or world._machine.parts
            or m.seams
            or world._options.keys() - {"gravity", "iterations"}
        ):
            raise ValueError(
                "Expected one soft solid with optional spherical robot probes and particles"
            )
        surface = next(iter(m.surfaces.values()))
        body = surface.model
        if not isinstance(body, SoftBody):
            raise ValueError("Expected a tetrahedral solid")
        super().__init__(
            body,
            worlds,
            world.dt,
            gravity=world._arm.gravity
            if world._arm is not None
            else world._options.get("gravity", (0, 0, -9.81)),
            device=device,
            precision=precision,
            fragment_capacity=fragment_capacity,
        )
        self.forces.copy_(self._repeat(surface.force))
        self.iterations = world._options.get("iterations", 32 if world._arm else 64)
        if type(self.iterations) is not int or self.iterations < 1:
            raise ValueError("Expected positive iteration count")
        self.robot = None
        self.num_probes = len(world._spheres)
        if self.num_probes:
            self._bind_robot(world, surface)
        self.network = None
        if world._network is not None:
            self.network = world._network.on_device(
                lambda x: self._tensor(x).bool() if x.dtype == bool else self._tensor(x)
            )
        self.nodes = {
            k: self._repeat(v) for k, v in world._extra.items() if k.startswith("material.")
        }
        self.node_impulses = self._repeat(getattr(surface, "node_impulses", np.empty((0, 3))))
        self.outputs = [k for k in self.nodes if k != "material.force"]
        self._state.extend([self.nodes[k] for k in self.outputs] + [self.node_impulses])
        self.faces = (
            self.fracture.faces
            if self.fracture is not None
            else torch.tensor(body.surface[0], device=self.device, dtype=torch.long)
        )
        self.eye3 = self._tensor(np.eye(3))
        n_nodes = 0 if self.network is None else len(self.network.fixed)
        n = self.num_probes + n_nodes
        spec = None if self.network is None else self.network.spec
        self.radii = self._tensor(
            [s.radius for s in world._spheres] + ([spec.radius] * n_nodes if spec else [])
        )
        self.mu = self._tensor(
            [s.friction for s in world._spheres] + ([spec.friction] * n_nodes if spec else [])
        )
        node_mass = (
            np.where(world._network.fixed[:, 0], 0.0, 1 / spec.mass) if spec else np.empty(0)
        )
        self.indices = torch.cat(
            (
                self.faces.expand(n, -1, -1),
                (torch.arange(n, device=self.device) + len(body.x))[:, None, None].expand(
                    -1, len(self.faces), 1
                ),
            ),
            2,
        )
        self.mu = self.mu.repeat_interleave(len(self.faces))
        self.probe_inverse = self._tensor(np.r_[np.zeros(self.num_probes), node_mass])
        inputs = [self.targets, self.forces, self.pinned]
        if self.robot is not None:
            inputs.append(self.effort)
        if self.network is not None:
            inputs.append(self.nodes["material.force"])
        self._remember(*inputs)

    def _bind_robot(self, world, surface):
        self.q, self.v_joint, self.effort = [
            self._repeat(world._extra["arm." + k]) for k in ("q", "v", "effort")
        ]
        self.probe_impulses = self._repeat(surface.probe_impulses)
        self._state.extend([self.q, self.v_joint, self.probe_impulses])
        self.limits = None if world._effort_limits is None else self._tensor(world._effort_limits)
        # Reuse the same articulated dynamics and probe Jacobians as WorldBatch.
        batch = SimpleNamespace(
            _xp=torch,
            _array=self._tensor,
            _bad=self.invalid,
            dt=self.dt,
            _zero=self._tensor(np.zeros(self.worlds)),
            _link_density=None,
        )
        self.robot = SimpleNamespace(
            batch=batch,
            arm=world._arm,
            n=len(world._arm.axis),
            world=world,
            identity=self._tensor(np.eye(3)),
            zero3=self._tensor(np.zeros((self.worlds, 3))),
            gravity=self.gravity,
            probes=[(s, self._tensor(s.center), None, None) for s in world._spheres],
        )
        prepare_arm(self.robot)

    def _couple(self, x, v, disp, fracture):
        probes = []
        if self.robot is not None:
            if self.limits is not None:
                self.invalid.logical_or_((abs(self.effort) > self.limits).any(1))
            tree = Tree(
                self.robot,
                {
                    (None, "arm.q"): self.q,
                    (None, "arm.v"): self.v_joint,
                    (None, "arm.effort"): self.effort,
                },
            )
            probes = list(batch_probes(self.robot, tree, self.v_joint))
        start = x[:, :0]
        motion = start
        out = {}
        if self.network is not None:
            reaction, out = self.network.advance(
                torch, self.nodes, self.gravity[:, None], self.dt, -np.inf, probes
            )
            start = self.nodes["material.position"]
            motion = self.dt * out["material.velocity"]
            if self.robot is not None:
                tree.velocity = tree.velocity + self.dt * mv(tree.inverse, reaction)
        end_points = start + motion
        count = self.num_probes
        if count:
            center = torch.stack([s[0] for s in probes], 1)
            linear = torch.stack([s[1] for s in probes], 1)
            angular = torch.stack([s[2] for s in probes], 1)
            dq = (self.dt * tree.velocity).contiguous()
            end_points = torch.cat((center + mv(linear, dq[:, None]), end_points), 1)
            start = torch.cat((center, start), 1)
            motion = torch.cat((torch.zeros_like(center), motion), 1)
        p = start[:, :, None]
        radius = self.radii[None, :, None, None]
        tri = self.x[:, None, self.faces]
        end = x[:, None, self.faces]
        node_end = end_points[:, :, None]
        low = torch.minimum(tri, end).amin(-2)
        high = torch.maximum(tri, end).amax(-2)
        hit = (
            (low <= torch.maximum(p, node_end) + radius)
            & (high >= torch.minimum(p, node_end) - radius)
        ).all(-1)
        if fracture is not None:
            hit &= fracture.exposed[:, None]
        bary = _closest(tri, p, self.eye3)
        delta = (bary[..., None] * tri).sum(-2) - p
        dist = torch.linalg.vector_norm(delta, dim=-1)
        self.invalid.logical_or_((hit & (dist < 1e-12)).flatten(1).any(1))
        normal = delta / dist.clamp_min(1e-12)[..., None]
        coeff = torch.cat((bary, -torch.ones_like(dist[..., None])), -1)
        ids = self.indices.reshape(1, -1, 4).expand(self.worlds, -1, -1)
        if fracture is None:
            # Pin masks can differ by lane and change after graph capture.
            mobility = torch.where(self.pinned, 0.0, self.mass[:, 0].reciprocal())
        else:
            mobility = fracture.inverse
            corners = fracture.labels[:, self.faces]
            ids = torch.cat(
                (
                    corners[:, None].expand(-1, hit.shape[1], -1, -1),
                    ids.view(*hit.shape, 4)[..., 3:],
                ),
                -1,
            ).flatten(1, 2)
        weighted = torch.cat(
            (
                coeff[..., :3] * mobility[:, self.faces][:, None],
                coeff[..., 3:] * self.probe_inverse[None, :, None, None],
            ),
            -1,
        )
        inverse = _dot(weighted, coeff)
        robot_args = (None, None, None, None, None, 0, 0)
        if count:
            n = normal[:, :count]
            # Match the lever of the barycentric impulse on the solid.
            lever = delta[:, :count]
            jac = linear[:, :, None] - skew(torch, lever) @ angular[:, :, None]
            response = tree.inverse[:, None, None] @ jac.transpose(-1, -2)
            mobility = jac @ response
            axis = mv(mobility, n)
            kn = _dot(n, axis)
            kt = 2 * inverse[:, :count] + mobility.diagonal(dim1=-2, dim2=-1).sum(-1) - kn
            inverse[:, :count] += kn
            robot_args = (
                dq,
                jac.transpose(-1, -2).contiguous(),
                response.contiguous(),
                axis.contiguous(),
                kt.contiguous(),
                count * len(self.faces),
                self.robot.n,
            )
        groups = [
            Rows(
                ids,
                coeff.flatten(1, 2),
                weighted.flatten(1, 2),
                normal.flatten(1, 2),
                (dist - radius[..., 0]).flatten(1),
                inverse.flatten(1),
                hit.flatten(1),
                self.mu,
            )
        ]
        if fracture is not None:
            groups.extend(fracture.rows)
        disp = torch.cat((disp, motion), 1).contiguous()
        lam = project(disp, groups, self.iterations, robot_args)
        mesh = disp[:, : x.shape[1]]
        if fracture is not None:
            mesh = fracture.expand(mesh)
        impulses = -lam[:, : ids.shape[1]].reshape_as(normal).sum(2) / self.dt
        extra = []
        if count:
            extra = [self.q + dq, dq / self.dt, impulses[:, :count]]
        if self.network is not None:
            movement = disp[:, x.shape[1] + count :]
            out["material.position"] = self.nodes["material.position"] + movement
            out["material.velocity"] = movement / self.dt
        return (
            self.x + mesh,
            mesh / self.dt,
            extra + [out[k] for k in self.outputs] + [impulses[:, count:]],
        )
