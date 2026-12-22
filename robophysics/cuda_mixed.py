"""Batched robot tools and breakable particles coupled to a tetrahedral solid on CUDA."""

from types import SimpleNamespace

import numpy as np
import torch
import triton
import triton.language as tl

from ._batch_arm import Tree, mv, prepare_arm, skew
from .bonded import batch_probes
from .cuda_elastic import CudaElastic
from .elastic import SoftBody
from .world import World


@triton.jit
def _project(
    D,
    Ids,
    C,
    W,
    N,
    Gap,
    Inv,
    Order,
    Count,
    Lam,
    B,
    R,
    V,
    Mu,
    F,
    iterations,
    Dq,
    J,
    Response,
    KnAxis,
    Kt,
    RobotRows,
    JOINTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One thread per world. Sweep the candidate list in CPU order so rows
    # sharing a particle or mesh vertex observe the preceding correction.
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    count = tl.load(Count + lane, lane < B, 0)
    width = tl.max(count, 0)
    for step in range(iterations * width):
        slot = step % width
        live = slot < count
        index = tl.load(Order + lane * R + slot, live, 0)
        row = lane * R + index
        dx = tl.load(D + lane * V * 3, lane < B, 0.0) * 0.0
        dy = dx
        dz = dx
        for k in tl.static_range(4):
            off = 3 * (lane * V + tl.load(Ids + 4 * index + k, live, 0))
            coeff = tl.load(C + 4 * row + k, live, 0.0)
            dx += coeff * tl.load(D + off, live, 0.0)
            dy += coeff * tl.load(D + off + 1, live, 0.0)
            dz += coeff * tl.load(D + off + 2, live, 0.0)
        if JOINTS:
            robot = live & (index < RobotRows)
            base = (lane * RobotRows + index) * JOINTS * 3
            for j in tl.static_range(JOINTS):
                dq = tl.load(Dq + lane * JOINTS + j, robot, 0.0)
                dx -= dq * tl.load(J + base + 3 * j, robot, 0.0)
                dy -= dq * tl.load(J + base + 3 * j + 1, robot, 0.0)
                dz -= dq * tl.load(J + base + 3 * j + 2, robot, 0.0)
        nx = tl.load(N + 3 * row, live, 0.0)
        ny = tl.load(N + 3 * row + 1, live, 0.0)
        nz = tl.load(N + 3 * row + 2, live, 0.0)
        lx = tl.load(Lam + 3 * row, live, 0.0)
        ly = tl.load(Lam + 3 * row + 1, live, 0.0)
        lz = tl.load(Lam + 3 * row + 2, live, 0.0)
        old = nx * lx + ny * ly + nz * lz
        vn = nx * dx + ny * dy + nz * dz
        inv = tl.load(Inv + row, live, 1.0)
        pn = tl.maximum(0.0, old - (tl.load(Gap + row, live, 0.0) + vn) / inv)
        kt = 2 * inv
        if JOINTS:
            # The normal correction also changes slip on an articulated link.
            loc = lane * RobotRows + index
            dx += (pn - old) * tl.load(KnAxis + loc * 3, robot, 0.0)
            dy += (pn - old) * tl.load(KnAxis + loc * 3 + 1, robot, 0.0)
            dz += (pn - old) * tl.load(KnAxis + loc * 3 + 2, robot, 0.0)
            vn = nx * dx + ny * dy + nz * dz
            kt = tl.where(robot, tl.load(Kt + loc, robot, 1.0), kt)
        inv_t = tl.where(kt > 1e-14, 1.0 / kt, 0.0)
        tx = lx - nx * old - (dx - nx * vn) * inv_t
        ty = ly - ny * old - (dy - ny * vn) * inv_t
        tz = lz - nz * old - (dz - nz * vn) * inv_t
        mu = tl.load(Mu + index // F, live, 0.0)
        scale = tl.minimum(1.0, mu * pn / tl.maximum(1e-30, tl.sqrt(tx * tx + ty * ty + tz * tz)))
        ax = nx * pn + tx * scale
        ay = ny * pn + ty * scale
        az = nz * pn + tz * scale
        if JOINTS:
            for j in tl.static_range(JOINTS):
                ptr = Dq + lane * JOINTS + j
                corr = (
                    tl.load(Response + base + 3 * j, robot, 0.0) * (ax - lx)
                    + tl.load(Response + base + 3 * j + 1, robot, 0.0) * (ay - ly)
                    + tl.load(Response + base + 3 * j + 2, robot, 0.0) * (az - lz)
                )
                tl.store(ptr, tl.load(ptr, robot, 0.0) - corr, robot)
        tl.store(Lam + 3 * row, ax, live)
        tl.store(Lam + 3 * row + 1, ay, live)
        tl.store(Lam + 3 * row + 2, az, live)
        for k in tl.static_range(4):
            off = 3 * (lane * V + tl.load(Ids + 4 * index + k, live, 0))
            factor = tl.load(W + 4 * row + k, live, 0.0)
            tl.store(D + off, tl.load(D + off, live, 0.0) + factor * (ax - lx), live)
            tl.store(D + off + 1, tl.load(D + off + 1, live, 0.0) + factor * (ay - ly), live)
            tl.store(D + off + 2, tl.load(D + off + 2, live, 0.0) + factor * (az - lz), live)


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

    def __init__(self, world, worlds, *, precision="float64", device="cuda"):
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
        self.faces = torch.tensor(body.surface[0], device=self.device, dtype=torch.long)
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
        self.rows = torch.arange(n * len(self.faces), device=self.device, dtype=torch.int32)
        self.inv_mass = self._tensor(
            np.r_[
                np.where(body.pinned, 0.0, 1 / body.mass),
                np.zeros(self.num_probes),
                node_mass,
            ]
        )[self.indices]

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

    def _couple(self, x, v):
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
        bary = _closest(tri, p, self.eye3)
        delta = (bary[..., None] * tri).sum(-2) - p
        dist = torch.linalg.vector_norm(delta, dim=-1)
        self.invalid.logical_or_((hit & (dist < 1e-12)).flatten(1).any(1))
        normal = delta / dist.clamp_min(1e-12)[..., None]
        coeff = torch.cat((bary, -torch.ones_like(dist[..., None])), -1)
        weighted = coeff * self.inv_mass
        inverse = _dot(weighted, coeff)
        robot_args = (None, None, None, None, None, 0, 0)
        if count:
            n = normal[:, :count]
            lever = n * radius[:, :count]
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
        active = (hit & (inverse > 1e-14)).flatten(1)
        # Compact without a host read or a data-dependent allocation.
        order = torch.where(active, self.rows, len(self.rows)).sort(1).values
        active_count = active.sum(1, dtype=torch.int32)
        disp = torch.cat((x - self.x, motion), 1).contiguous()
        lam = torch.zeros_like(normal, memory_format=torch.contiguous_format)
        _project[(triton.cdiv(self.worlds, 32),)](
            disp,
            self.indices,
            coeff.contiguous(),
            weighted.contiguous(),
            normal.contiguous(),
            (dist - radius[..., 0]).contiguous(),
            inverse.contiguous(),
            order,
            active_count,
            lam,
            self.worlds,
            len(self.rows),
            disp.shape[1],
            self.mu,
            len(self.faces),
            self.iterations,
            *robot_args,
            BLOCK=32,
            num_warps=1,
        )
        mesh = disp[:, : x.shape[1]]
        impulses = -lam.sum(2) / self.dt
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
