"""Device-side sphere collision detection for articulated WorldBatch scenes."""

import numpy as np
import torch

from ._batch_arm import dot, mv, skew
from ._batch_contact import Contact
from ._cuda_islands import partition, solve
from ._cuda_tree import TreePlan
from .contact import Sphere


def _roots(arm):
    """Joints below the same first movable ancestor share an inertia block."""
    roots = [-1]
    joints = np.empty(len(arm.axis), dtype=np.int64)
    count = 0
    for parent, joint in zip(arm.parent[1:], arm.joint[1:], strict=True):
        root = roots[parent]
        if joint >= 0:
            if root < 0:
                root = count
                count += 1
            joints[joint] = root
        roots.append(root)
    return count, roots, joints


class RobotContacts:
    def __init__(self, s, capacity):
        w, batch = s.world, s.batch
        if (
            not s.n
            or s.width > 1024
            or s.closures
            or s.fixtures
            or s.network is not None
            or s.cups
            or s.pad is not None
            or s.surfaces
            or w._options.get("continuous")
            or any(type(p) is not Sphere for p in w._spheres)
            or any(b.radius is None for b in (*w._bodies, *s.fixed))
        ):
            raise ValueError(
                "contact_capacity requires an unconstrained robot tree with rigid spheres, default contact laws and at most 1024 velocity coordinates"
            )
        count, roots, joints = _roots(s.arm)
        self.tree = None if w._free_root else TreePlan(s, joints)
        self.dry = batch._array(s.dry * s.dt)
        self.slip = batch._array(s.slip.copy())
        nb = len(w._bodies)
        probes = w._spheres
        fixed = w._options["scene"].shapes if s.fixed else ()
        sites = (*w._bodies, *probes, *fixed)
        names = [f"body.{i}" for i in range(nb)] + [f"probe.{i}" for i in range(len(probes))]
        names += [f"fixed.{i}" for i in range(len(fixed))] + ["floor"]
        floor = len(sites)
        obstacles = range(nb + len(probes), floor)
        # Retain the scalar pair order within each island.
        pairs = []
        if np.isfinite(s.floor):
            pairs.extend((i, floor) for i in range(nb))
        for i, p in enumerate(probes, nb):
            if np.isfinite(s.floor) and p.floor_contact:
                pairs.append((i, floor))
            pairs.extend((j, i) for j in range(nb))
        pairs.extend((nb + i, nb + j) for i, j in s.link_pairs)
        for i in range(nb, nb + len(probes)):
            pairs.extend((i, j) for j in obstacles)
        for i in range(nb):
            pairs.extend((i, j) for j in obstacles)
            pairs.extend((i, j) for j in range(i))
        if not pairs:
            raise ValueError("contact_capacity requires at least one candidate pair")

        array = batch._array
        self.capacity = min(capacity, len(pairs))
        self.nodes = array(np.arange(count + nb))
        self.owners = array(np.r_[joints, np.repeat(count + np.arange(nb), 6)])
        owner = np.array(
            [count + i for i in range(nb)]
            + [roots[p.body] for p in probes]
            + [-1] * (len(fixed) + 1)
        )
        a, b = np.asarray(pairs).T
        first, second = owner[a], owner[b]
        # A fixed surface contributes no dynamic coordinate.
        self.first = array(np.maximum(np.where(first < 0, second, first), 0))
        self.second = array(np.maximum(np.where(second < 0, first, second), 0))
        self.a, self.b = array(a), array(b)
        self.floor = array(b == floor)
        self.at_surface = array((b == floor) | ((a >= nb) & (b >= nb + len(probes))))
        radius = np.array([site.radius for site in sites] + [0.0])
        friction = np.array([site.friction for site in sites] + [s.floor_mu])
        self.ra, self.rb = array(radius[a]), array(radius[b])
        self.mu = array(np.sqrt(friction[a] * friction[b]))
        self.sequence = array(np.arange(len(pairs)))
        self.lanes = s.lanes[:, None]
        self.peak = torch.zeros(batch.size, device=batch.device, dtype=torch.long)
        self.fields = batch._zero.new_zeros((batch.size, len(pairs), 3, 3))
        for k, (i, j) in enumerate(pairs):
            s.records.append(Contact(names[i], names[j], *self.fields[:, k].unbind(1)))
        # Constant Jacobians for free centers and static sites.
        self.linear = batch._zero.new_zeros((len(sites) + 1, 3, s.width))
        self.angular = torch.zeros_like(self.linear)
        for i in range(nb):
            start = s.n + 6 * i
            self.linear[i, :, start : start + 3] = s.identity
            self.angular[i, :, start + 3 : start + 6] = s.identity

    def _geometry(self, s, tree, x, velocity):
        bodies = s.world._bodies
        centers = [x[b, "position"] for b in bodies]
        linear = self.linear.expand(len(velocity), -1, -1, -1).clone()
        angular = self.angular.expand_as(linear).clone()
        if s.probes:
            if self.tree is not None:
                points, lin, ang = self.tree.probes
            else:
                probes, _, _ = s._sites(x, tree)
                points = torch.stack([p.center for p in probes], 1)
                links = [
                    tree.jacobian(p.body, site.center, s.n)
                    for p, site in zip(s.world._spheres, probes, strict=True)
                ]
                lin = torch.stack([a for a, _ in links], 1)
                ang = torch.stack([b for _, b in links], 1)
            region = slice(len(bodies), len(bodies) + len(s.probes))
            linear[:, region, :, : s.n] = lin
            angular[:, region, :, : s.n] = ang
            centers.extend(points.unbind(1))
        centers.extend(p.center.expand_as(s.zero3) for p in s.fixed)
        centers.append(s.zero3)
        centers = torch.stack(centers, 1)
        # Angular motion at the point is tangential. Center velocities
        # therefore suffice for the normal approach test on spheres.
        speeds = mv(linear, velocity[:, None])
        delta = centers[:, self.a] - centers[:, self.b]
        distance = torch.sqrt(dot(delta, delta))
        s.batch._bad |= ((distance < 1e-14) & ~self.floor).any(1)
        normal = torch.where(
            self.floor[:, None], s.up, delta / distance.clamp_min(1e-14)[..., None]
        )
        gap = torch.where(self.floor, centers[:, self.a, 2] - s.floor, distance - self.rb) - self.ra
        point = (
            centers[:, self.a]
            - (self.ra + torch.where(self.at_surface, 0.0, gap * 0.5))[..., None] * normal
        )
        self.fields[:, :, 0] = point
        self.fields[:, :, 1] = normal
        closing = dot(speeds[:, self.a] - speeds[:, self.b], normal)
        potential = (gap <= 1e-7) | (gap + s.dt * closing <= 0)
        size = potential.sum(1)
        self.peak.copy_(torch.maximum(self.peak, size))
        s.batch._bad |= size > self.capacity
        # Compact in candidate order without a variable-length host transfer.
        ids = torch.argsort(self.sequence + (~potential) * len(self.sequence), dim=1)[
            :, : self.capacity
        ]
        lane = self.lanes
        p = point[lane, ids]

        def jacobian(index):
            site = lane, index[ids]
            return linear[site] - skew(torch, p - centers[site]) @ angular[site]

        jac = jacobian(self.a) - jacobian(self.b)
        return ids, jac, normal[lane, ids], gap[lane, ids], potential[lane, ids]

    def advance(self, s, tree, x, velocity, inverse):
        ids, jac, normal, gap, possible = self._geometry(s, tree, x, velocity)
        # One matrix product per lane avoids broadcasting a full inverse
        # inertia matrix into every candidate slot.
        weighted = jac.flatten(1, 2) @ inverse.transpose(-1, -2)
        response = weighted.reshape_as(jac).transpose(-1, -2)
        k = jac @ response
        kn = dot(normal, mv(k, normal))
        kt = k[..., 0, 0] + k[..., 1, 1] + k[..., 2, 2] - kn
        active = possible & (kn >= 1e-14)
        target = torch.where(gap > 0, -gap, 0.2 * (-gap - 1e-7).clamp_min(0)) / s.dt
        mu = self.mu[ids]
        if s.batch._friction_scale is not None:
            mu = mu * s.batch._friction_scale
        zero = torch.zeros_like(kn)
        params = torch.stack(
            (
                active,
                target,
                1 / torch.where(active, kn, 1.0),
                torch.where(kt >= 1e-14, 1 / kt, 0.0),
                mu,
                zero,
                zero,
            ),
            -1,
        )
        data = torch.cat((normal, params), -1).transpose(0, 1).contiguous()
        plan = partition(self.nodes, self.owners, self.first[ids], self.second[ids], active)
        if s.budget is not None:
            s.budget.contact_islands = (plan[3].diff(dim=1) > 0).sum(1)
            s.budget.contact_count = active.sum(1)

        velocity = velocity.contiguous()
        impulses = torch.zeros_like(normal)
        if s.history is not None:
            old = s.history.values[self.lanes, ids]
            delta = self.fields[self.lanes, ids, 0] - old[..., :3]
            eligible = (
                active
                & (target.abs() < 0.1)
                & (dot(normal, mv(jac, velocity[:, None])).abs() < 0.1)
            )
            load = dot(old[..., 6:], normal)
            match = (
                eligible
                & (dot(delta, delta) < 0.002**2)
                & (dot(old[..., 3:6], normal) > 0.995)
                & (load > 0)
            )
            tangent = old[..., 6:] - load[..., None] * normal
            scale = (mu * load / torch.sqrt(dot(tangent, tangent)).clamp_min(1e-20)).clamp(0.0, 1.0)
            impulses = torch.where(
                match[..., None], load[..., None] * normal + scale[..., None] * tangent, 0.0
            )
            velocity = velocity + mv(response, impulses).sum(1)
            if s.budget is not None:
                s.budget.warm_starts = match.sum(1)
        limits = velocity.new_empty((0,))
        if s.limits is not None or s.speed is not None or s.dry.any():
            limits = velocity.new_empty((s.n, len(velocity), 4))
            if s.limits is None:
                limits[..., 0], limits[..., 1] = -torch.inf, torch.inf
            else:
                limits[..., :2] = (
                    s.position_bounds[:, None] - x[None, "arm.q"].T[..., None]
                ) / s.dt
            if s.speed is not None:
                limits[..., 0] = torch.maximum(limits[..., 0], -s.speed_bound[:, None])
                limits[..., 1] = torch.minimum(limits[..., 1], s.speed_bound[:, None])
            limits[..., 2] = self.dry[:, None]
            limits[..., 3] = self.slip[:, None]
        impulses = impulses.transpose(0, 1).contiguous()
        velocity = solve(
            s,
            velocity,
            inverse,
            jac.transpose(0, 1).contiguous(),
            response.transpose(0, 1).contiguous(),
            data,
            impulses,
            limits,
            plan,
        )
        impulses = impulses.transpose(0, 1)
        s.batch._bad |= ~torch.isfinite(impulses).all((1, 2))
        self.fields[:, :, 2] = 0.0
        self.fields[self.lanes, ids, 2] = impulses
        if s.history is not None:
            keep = eligible & (dot(normal, impulses) > 0)
            s.history.values.zero_()
            s.history.values[self.lanes, ids] = torch.where(
                keep[..., None], self.fields[self.lanes, ids].flatten(2), 0.0
            )
        return velocity
